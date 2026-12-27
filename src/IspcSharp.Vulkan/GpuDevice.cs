using System;
using System.Collections.Generic;
using System.Diagnostics;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IspcSharp.Vulkan;

/// <summary>A Vulkan 1.3 compute queue, with persistent buffers and cached pipelines.</summary>
public sealed unsafe partial class GpuDevice : IDisposable, IGpuDispatcher
{
    private readonly Vk _vk = Vk.GetApi();
    private readonly System.Threading.Lock _gate = new();
    private readonly HashSet<GpuBuffer> _buffers = [];
    private Instance _instance;
    private Device _device;
    private Queue _queue;
    private uint _family;
    private CommandBuffer Commands => _current._commands;
    private PhysicalDeviceMemoryProperties _memory;
    private PhysicalDeviceLimits _limits;
    private Allocation _staging;
    private bool _disposed;

    public string Name { get; private set; } = "";
    public bool IsSoftware { get; private set; }

    /// <summary>Native 32-lane shuffles are available for compatible manual kernels.</summary>
    public bool SubgroupShuffle32Enabled { get; private set; }
    /// <summary>True when compute subgroup arithmetic is available and enabled for generated reductions.</summary>
    public bool SubgroupArithmeticEnabled { get; private set; }

    /// <summary>Full 32-lane compute subgroups with arithmetic and relative shuffles.</summary>
    public bool FullSubgroups32Enabled { get; private set; }
    /// <summary>Dedicated transfer queue for unprofiled, asynchronous copy batches.</summary>
    public bool TransferQueueEnabled => _transferQueue.Handle != 0;

    /// <summary>Maximum local X size for a one-dimensional compute workgroup.</summary>
    public uint MaxLinearGroupSize => Math.Min(_limits.MaxComputeWorkGroupInvocations, _limits.MaxComputeWorkGroupSize[0]);

    public bool SupportsLargeMatrixTiles => _limits.MaxComputeWorkGroupInvocations >= 256 &&
        _limits.MaxComputeWorkGroupSize[0] >= 16 && _limits.MaxComputeWorkGroupSize[1] >= 16;
    public bool SupportsInt64 { get; private set; }
    public bool SupportsFloat64 { get; private set; }

    private GpuDevice() => _current = _primary;

    public static GpuDevice Create() => Create(enableSubgroupArithmetic: true);

    /// <summary>Pass false to force shared-memory reductions even on subgroup-capable devices.</summary>
    public static GpuDevice Create(bool enableSubgroupArithmetic)
        => Create(enableSubgroupArithmetic, enableTransferQueue: false);

    /// <summary>Opt in to a separate copy queue where available. Submission order is preserved.</summary>
    public static GpuDevice Create(bool enableSubgroupArithmetic, bool enableTransferQueue)
    {
        var gpu = new GpuDevice();
        try
        {
            gpu.Initialize(enableSubgroupArithmetic, enableTransferQueue);
            return gpu;
        }
        catch
        {
            gpu.Dispose();
            throw;
        }
    }

    private static void Check(Result result)
    {
        if (result != Result.Success)
            throw new InvalidOperationException($"Vulkan returned {result}.");
    }

    internal static bool SupportsSubgroupArithmetic(ShaderStageFlags stages, SubgroupFeatureFlags operations)
    {
        const SubgroupFeatureFlags Required = SubgroupFeatureFlags.BasicBit | SubgroupFeatureFlags.ArithmeticBit;
        return (stages & ShaderStageFlags.ComputeBit) != 0 && (operations & Required) == Required;
    }

    private void Initialize(bool enableSubgroupArithmetic, bool enableTransferQueue)
    {
        var app = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version13 };
        var instanceInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &app };
        Check(_vk.CreateInstance(in instanceInfo, null, out _instance));

        uint count = 0;
        Check(_vk.EnumeratePhysicalDevices(_instance, &count, null));
        var devices = new PhysicalDevice[count];
        fixed (PhysicalDevice* p = devices)
            Check(_vk.EnumeratePhysicalDevices(_instance, &count, p));

        PhysicalDevice selected = default;
        uint family = 0;
        int best = 0;
        foreach (var physical in devices)
        {
            _vk.GetPhysicalDeviceProperties(physical, out var props);
            if (props.ApiVersion < Vk.Version13)
                continue;
            int score = props.DeviceType switch
            {
                PhysicalDeviceType.DiscreteGpu => 4,
                PhysicalDeviceType.IntegratedGpu => 3,
                PhysicalDeviceType.Cpu => 1,
                _ => 2
            };
            if (score <= best)
                continue;
            uint families = 0;
            _vk.GetPhysicalDeviceQueueFamilyProperties(physical, &families, null);
            var queues = new QueueFamilyProperties[families];
            fixed (QueueFamilyProperties* q = queues)
                _vk.GetPhysicalDeviceQueueFamilyProperties(physical, &families, q);
            int index = Array.FindIndex(queues, q => (q.QueueFlags & QueueFlags.ComputeBit) != 0);
            if (index < 0)
                continue;
            _transferFamily = enableTransferQueue ? Array.FindIndex(queues, q =>
                (q.QueueFlags & (QueueFlags.ComputeBit | QueueFlags.GraphicsBit | QueueFlags.TransferBit)) == QueueFlags.TransferBit) : -1;
            best = score;
            family = (uint)index;
            selected = physical;
            _timestampBits = queues[index].TimestampValidBits;
            Name = new string((sbyte*)props.DeviceName);
            IsSoftware = props.DeviceType == PhysicalDeviceType.Cpu;
            _limits = props.Limits;
        }

        if (best == 0)
            throw new PlatformNotSupportedException("No Vulkan 1.3 compute device found.");

        var sizes = new PhysicalDeviceSubgroupSizeControlProperties { SType = StructureType.PhysicalDeviceSubgroupSizeControlProperties };
        var subgroup = new PhysicalDeviceSubgroupProperties { SType = StructureType.PhysicalDeviceSubgroupProperties, PNext = &sizes };
        var properties = new PhysicalDeviceProperties2 { SType = StructureType.PhysicalDeviceProperties2, PNext = &subgroup };
        _vk.GetPhysicalDeviceProperties2(selected, &properties);
        SubgroupArithmeticEnabled = enableSubgroupArithmetic &&
            SupportsSubgroupArithmetic(subgroup.SupportedStages, subgroup.SupportedOperations);
        SubgroupShuffle32Enabled = SubgroupArithmeticEnabled && subgroup.SubgroupSize == 32 &&
            (subgroup.SupportedOperations & SubgroupFeatureFlags.ShuffleBit) != 0;

        var full = new PhysicalDeviceSubgroupSizeControlFeatures { SType = StructureType.PhysicalDeviceSubgroupSizeControlFeatures };
        var capabilities = new PhysicalDeviceFeatures2 { SType = StructureType.PhysicalDeviceFeatures2, PNext = &full };
        _vk.GetPhysicalDeviceFeatures2(selected, &capabilities);
        // SPIR-V 1.6 permits varying subgroup sizes. Never index scratch by a
        // presumed warp width on hardware with variable-sized subgroups.
        FullSubgroups32Enabled = SubgroupArithmeticEnabled && sizes.MinSubgroupSize == 32 &&
            sizes.MaxSubgroupSize == 32 && full.ComputeFullSubgroups &&
            (subgroup.SupportedOperations & SubgroupFeatureFlags.ShuffleRelativeBit) != 0;
        full.SubgroupSizeControl = false;
        full.ComputeFullSubgroups = FullSubgroups32Enabled;

        _vk.GetPhysicalDeviceMemoryProperties(selected, out _memory);
        float priority = 1;
        var queueInfo = new DeviceQueueCreateInfo
        {
            SType = StructureType.DeviceQueueCreateInfo,
            QueueFamilyIndex = family,
            QueueCount = 1,
            PQueuePriorities = &priority
        };
        var queuesInfo = stackalloc DeviceQueueCreateInfo[2];
        queuesInfo[0] = queueInfo;
        queuesInfo[1] = queueInfo;
        queuesInfo[1].QueueFamilyIndex = (uint)_transferFamily;
        var available = capabilities.Features;
        SupportsInt64 = available.ShaderInt64;
        SupportsFloat64 = available.ShaderFloat64;
        var features = new PhysicalDeviceFeatures { ShaderInt64 = SupportsInt64, ShaderFloat64 = SupportsFloat64 };
        var deviceInfo = new DeviceCreateInfo
        {
            SType = StructureType.DeviceCreateInfo,
            PEnabledFeatures = &features,
            PNext = FullSubgroups32Enabled ? &full : null,
            QueueCreateInfoCount = _transferFamily < 0 ? 1u : 2u,
            PQueueCreateInfos = queuesInfo
        };
        Check(_vk.CreateDevice(selected, in deviceInfo, null, out _device));
        _vk.GetDeviceQueue(_device, family, 0, out _queue);
        _family = family;
        InitializeSlot(_primary);
        if (_transferFamily >= 0)
            InitializeTransferQueue();
    }

    /// <summary>Allocate uninitialized storage. Subword elements use a 32-bit slot on the device.</summary>
    public GpuBuffer<T> Allocate<T>(int length) where T : unmanaged
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int stride = GpuLayout<T>.Stride;
            if (length < 0 || (long)length * stride > Math.Min(int.MaxValue, _limits.MaxStorageBufferRange))
                throw new ArgumentOutOfRangeException(nameof(length));
            var storage = AllocateStorage(Math.Max(1, length) * stride, staging: false);
            var buffer = new GpuBuffer<T>(this, storage, length);
            _ = _buffers.Add(buffer);
            return buffer;
        }
    }

    public GpuBuffer<T> Upload<T>(T[,] data) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(data);
        return Upload<T>(data.Length == 0 ? default :
            System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(ref data[0, 0], data.Length));
    }

    public GpuBuffer<T> Upload<T>(T[] data) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(data);
        return Upload(data.AsSpan());
    }

    public GpuBuffer<T> Upload<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        var buffer = Allocate<T>(data.Length);
        try
        {
            buffer.Upload(data);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    private Allocation AllocateStorage(int bytes, bool staging, bool mappedStorage = false)
    {
        var usage = BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit;
        if (!staging || mappedStorage)
            usage |= BufferUsageFlags.StorageBufferBit | BufferUsageFlags.IndirectBufferBit;
        var info = new BufferCreateInfo { SType = StructureType.BufferCreateInfo, Size = (ulong)bytes, Usage = usage };
        uint* families = stackalloc uint[] { _family, (uint)_transferFamily };
        if (TransferQueueEnabled)
        {
            info.SharingMode = SharingMode.Concurrent;
            info.QueueFamilyIndexCount = 2;
            info.PQueueFamilyIndices = families;
        }

        Check(_vk.CreateBuffer(_device, in info, null, out var buffer));
        DeviceMemory memory = default;
        try
        {
            _vk.GetBufferMemoryRequirements(_device, buffer, out var requirements);
            var flags = staging ? MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit
                                : MemoryPropertyFlags.DeviceLocalBit;
            uint type = FindMemoryType(requirements.MemoryTypeBits, flags, staging);
            var alloc = new MemoryAllocateInfo
            {
                SType = StructureType.MemoryAllocateInfo,
                AllocationSize = requirements.Size,
                MemoryTypeIndex = type
            };
            Check(_vk.AllocateMemory(_device, in alloc, null, out memory));
            Check(_vk.BindBufferMemory(_device, buffer, memory, 0));
            void* address = null;
            if (staging)
                Check(_vk.MapMemory(_device, memory, 0, (ulong)bytes, 0, &address));
            return new Allocation(buffer, memory, bytes, (nint)address);
        }
        catch
        {
            Free(new Allocation(buffer, memory, bytes));
            throw;
        }
    }

    private uint FindMemoryType(uint bits, MemoryPropertyFlags required, bool staging)
    {
        uint found = uint.MaxValue;
        for (int i = 0; i < _memory.MemoryTypeCount; i++)
        {
            var flags = _memory.MemoryTypes[i].PropertyFlags;
            if ((bits & (1u << i)) == 0 || (flags & required) != required)
                continue;
            if (!staging || (flags & MemoryPropertyFlags.HostCachedBit) != 0)
                return (uint)i;
            found = (uint)i;
        }

        return found != uint.MaxValue ? found : throw new NotSupportedException($"No memory type for {required}.");
    }

    private void Validate(GpuBuffer buffer)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (buffer.Owner != this)
            throw new ArgumentException("Buffer belongs to another device.");
        ObjectDisposedException.ThrowIf(!_buffers.Contains(buffer), buffer);
    }

    private Span<byte> Map(int bytes)
    {
        if (_staging.Bytes < bytes)
        {
            Free(_staging);
            _staging = default;
            _staging = AllocateStorage(bytes, staging: true);
        }

        return new Span<byte>((void*)_staging.Mapped, bytes);
    }

    internal GpuProfile? Upload(GpuBuffer buffer, ReadOnlySpan<byte> source, int offset, bool profile = false)
    {
        lock (_gate)
        {
            Validate(buffer);
            if (profile)
                RequireTimestamps();
            if (source.IsEmpty)
                return profile ? GpuProfile.Empty : null;
            long start = profile ? Stopwatch.GetTimestamp() : 0;
            source.CopyTo(Map(source.Length));
            var timing = Copy(_staging.Buffer, buffer.Storage.Buffer, 0, offset, source.Length, profile);
            return profile ? ReadProfile(_primary, start, 1, timing) : null;
        }
    }

    internal GpuProfile? Download(GpuBuffer buffer, Span<byte> destination, int offset, bool profile = false)
    {
        lock (_gate)
        {
            Validate(buffer);
            if (profile)
                RequireTimestamps();
            if (destination.IsEmpty)
                return profile ? GpuProfile.Empty : null;
            long start = profile ? Stopwatch.GetTimestamp() : 0;
            var mapped = Map(destination.Length);
            var timing = Copy(buffer.Storage.Buffer, _staging.Buffer, offset, 0, destination.Length, profile);
            mapped.CopyTo(destination);
            return profile ? ReadProfile(_primary, start, 1, timing) : null;
        }
    }

    private (TimeSpan, TimeSpan) Copy(Buffer src, Buffer dst, int from, int to, int bytes, bool profile)
    {
        Begin();
        if (profile)
            StartQueries(2);
        var region = new BufferCopy { SrcOffset = (ulong)from, DstOffset = (ulong)to, Size = (ulong)bytes };
        _vk.CmdCopyBuffer(Commands, src, dst, 1, &region);
        if (profile)
            _vk.CmdWriteTimestamp(Commands, PipelineStageFlags.BottomOfPipeBit, Queries, 1);
        return Submit(profile);
    }

    private void Begin()
    {
        Drain();
        StartRecording(_primary, reusable: false);
    }

    private void StartRecording(Slot slot, bool reusable)
    {
        if (slot == _primary)
            _resident = null;
        _current = slot;
        slot._recording = null;
        if (slot != _transferSlot)
        {
            foreach (var pipeline in _pipelines.Values)
                pipeline.Descriptors[slot.Index]?.Reset();
        }

        Check(_vk.ResetCommandPool(_device, slot._pool, 0));
        var begin = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = reusable ? 0 : CommandBufferUsageFlags.OneTimeSubmitBit
        };
        Check(_vk.BeginCommandBuffer(Commands, in begin));
    }

    private (TimeSpan Submission, TimeSpan Wait) Submit(bool profile)
    {
        EndRecording();
        return Wait(_current, Enqueue(profile));
    }

    private void EndRecording()
    {
        // Publish transfer and compute writes to subsequent dispatches, copies and coherent host reads.
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.MemoryWriteBit,
            DstAccessMask = AccessFlags.MemoryReadBit | AccessFlags.MemoryWriteBit | AccessFlags.HostReadBit
        };
        _vk.CmdPipelineBarrier(Commands, PipelineStageFlags.AllCommandsBit,
            PipelineStageFlags.AllCommandsBit | PipelineStageFlags.HostBit, 0, 1, &barrier, 0, null, 0, null);
        Check(_vk.EndCommandBuffer(Commands));
    }

    private (long Start, long Submitted) Enqueue(bool profile)
    {
        var cmd = Commands;
        var submit = new SubmitInfo { SType = StructureType.SubmitInfo, CommandBufferCount = 1, PCommandBuffers = &cmd };
        long start = profile ? Stopwatch.GetTimestamp() : 0;
        var fence = _current._fence;
        Check(_vk.ResetFences(_device, 1, &fence));
        if (_current == _transferSlot)
            SubmitCopies(submit, fence);
        else
            Check(_vk.QueueSubmit(_queue, 1, &submit, fence));
        return (start, profile ? Stopwatch.GetTimestamp() : 0);
    }

    private (TimeSpan Submission, TimeSpan Wait) Wait(Slot slot, (long Start, long Submitted) timing)
    {
        var (start, submitted) = timing;
        var fence = slot._fence;
        Check(_vk.WaitForFences(_device, 1, &fence, true, ulong.MaxValue));
        return submitted != 0 ? (Stopwatch.GetElapsedTime(start, submitted), Stopwatch.GetElapsedTime(submitted)) : default;
    }

    private void Free(Allocation storage)
    {
        if (storage.Mapped != 0)
            _vk.UnmapMemory(_device, storage.Memory);
        if (storage.Buffer.Handle != 0)
            _vk.DestroyBuffer(_device, storage.Buffer, null);
        if (storage.Memory.Handle != 0)
            _vk.FreeMemory(_device, storage.Memory, null);
    }

    internal void Release(GpuBuffer buffer)
    {
        lock (_gate)
        {
            if (!_buffers.Contains(buffer))
                return;
            Drain();
            InvalidateRecordings();
            _ = _buffers.Remove(buffer);
            Free(buffer.Storage);
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
                return;
            Drain();
            _disposed = true;
            if (_device.Handle != 0)
            {
                _ = _vk.DeviceWaitIdle(_device);
                foreach (var pipeline in _pipelines.Values)
                    Destroy(pipeline);
                _pipelines.Clear();
                _completions?.CompleteAdding();
                _worker?.Join();
                _completions?.Dispose();
                foreach (var slot in _slots)
                    Destroy(slot);
                DestroyTransferQueue();
                Destroy(_primary);
                _idle.Clear();
                _workspace.Clear();
                foreach (var buffer in _buffers)
                    Free(buffer.Storage);
                _buffers.Clear();
                Free(_staging);
                _vk.DestroyDevice(_device, null);
            }

            if (_instance.Handle != 0)
                _vk.DestroyInstance(_instance, null);
            _vk.Dispose();
        }
    }
}
