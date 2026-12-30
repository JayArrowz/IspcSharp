using System;
using System.Collections.Generic;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

/// <summary>Binding indices for the multipass reduction emitted by the generator.</summary>
public sealed record GpuReduction(int Input, int Output, int Count)
{
    private readonly uint[]? _subgroupWords;
    /// <summary>Optional module using compute subgroup arithmetic, with the same bindings and dispatch size.</summary>
    public ReadOnlySpan<uint> SubgroupSpirv => _subgroupWords;

    public GpuReduction(int input, int output, int count, ReadOnlySpan<uint> subgroupSpirv)
        : this(input, output, count) => _subgroupWords = subgroupSpirv.ToArray();

    public int WordsPerElement { get; init; } = 1;
    public int Results { get; init; } = 1;

    // Older shaders process just one element per invocation.
    public uint ElementsPerGroup { get; init; } = 128;

    internal uint Groups(uint elements)
    {
        if (ElementsPerGroup < 128)
            throw new ArgumentOutOfRangeException(nameof(ElementsPerGroup));

        // One group also runs for an empty sum, writing its identity value.
        if (elements <= ElementsPerGroup)
            return 1;

        // Keep up to 128 groups busy for smaller inputs while leaving a single final pass.
        uint groups = 1 + ((elements - 1) / ElementsPerGroup);
        return Math.Max(groups, Math.Min(128, 1 + ((elements - 1) / 128)));
    }
}

/// <summary>Immutable shader and layout metadata supplied by the generator.</summary>
public sealed class GpuKernel(ReadOnlySpan<uint> spirv, int bindings, int uniforms, bool twoDimensional, int gathers = 0, int writes = 0, GpuReduction? reduction = null)
{
    public ReadOnlySpan<uint> Spirv => _words;
    public bool RequiresInt64 { get; init; }
    public bool RequiresFloat64 { get; init; }
    public int LinearBindings { get; init; }
    public int ScatterOutput { get; init; } = -1;
    public int AtomicBindings { get; init; }
    /// <summary>Logical elements per group for a single manual gang, or zero for full occupancy.</summary>
    public uint LogicalGroupWidth { get; init; }
    /// <summary>A single workgroup loops over a logical extent followed by the
    /// gang width in push constants. Its last binding holds the scalar result.</summary>
    public bool OrderedStream { get; init; }
    internal uint GroupWidth => LogicalGroupWidth == 0 ? LocalSizeX : LogicalGroupWidth;
    public uint LocalSizeX { get; init; } = twoDimensional ? 8u : 128u;
    public uint LocalSizeY { get; init; } = twoDimensional ? 8u : 1u;
    private readonly uint[] _words = spirv.ToArray();
    internal GpuReduction? Reduction { get; } = reduction;
    private readonly uint[] _full = [];
    /// <summary>Alternative SPIR-V with the same layout, using full 32-lane compute
    /// subgroups, subgroup arithmetic and relative shuffles. Use 1D groups divisible by 32.</summary>
    public ReadOnlyMemory<uint> FullSubgroupVariant { get => _full; init => _full = value.ToArray(); }
    private readonly uint[] _shuffle = [];
    public ReadOnlyMemory<uint> ShuffleVariant { get => _shuffle; init => _shuffle = value.ToArray(); }

    internal ReadOnlySpan<uint> SelectSpirv(bool useSubgroups)
        => useSubgroups && Reduction is { SubgroupSpirv.IsEmpty: false } ? Reduction.SubgroupSpirv : Spirv;

    internal bool CustomBounds { get; init; }
    internal int Gathers { get; } = gathers;
    internal int Writes { get; } = writes;
    internal int UserBindings { get; } = bindings;
    internal int Bindings => UserBindings + (Reduction is { Input: < 0 } || ScatterOutput >= 0 ? 1 : 0);
    internal int Uniforms { get; } = uniforms;
    internal bool TwoDimensional { get; } = twoDimensional;
}

public sealed unsafe partial class GpuDevice
{
    private readonly Dictionary<GpuKernel, ComputePipeline> _pipelines = [];

    private GpuBuffer<int>? _tickets;
    private GpuBuffer<float>? _scratchA;
    private GpuBuffer<float>? _scratchB;

    private sealed class ComputePipeline
    {
        public DescriptorSetLayout _setLayout;
        public readonly DescriptorBank?[] Descriptors = new DescriptorBank[MaxPending + 1];
        public PipelineLayout _layout;
        public Pipeline _pipeline;
    }

    // The primary command buffer can replay a resident dispatch without
    // retaining caller-owned spans or allocating arrays on each rebind.
    private GpuKernel? _resident;
    private int _residentWidth, _residentHeight;
    private readonly GpuBuffer[] _bindings = new GpuBuffer[32];
    private readonly uint[] _constants = new uint[32];

    /// <summary>Entry point for generated methods. Only pass trusted shader binaries.</summary>
    public void Dispatch(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms,
        params ReadOnlySpan<GpuBuffer> buffers)
    {
        lock (_gate)
        {
            ValidateDispatch(kernel, width, height, uniforms, buffers);
            if (kernel.Reduction == null && (width == 0 || height == 0))
                return;
            Drain();
            _current = _primary;
            if (_resident == kernel && width == _residentWidth && height == _residentHeight &&
                uniforms.SequenceEqual(_constants.AsSpan(0, uniforms.Length)) &&
                buffers.SequenceEqual(_bindings.AsSpan(0, buffers.Length)))
            {
                Replays++;
            }
            else
            {
                StartRecording(_primary, reusable: true);
                Record(kernel, width, height, uniforms, buffers);
                EndRecording();
                uniforms.CopyTo(_constants);
                buffers.CopyTo(_bindings);
                _resident = kernel;
                _residentWidth = width;
                _residentHeight = height;
            }

            _ = Wait(_primary, Enqueue(profile: false));
        }
    }

    private static (uint X, uint Y) Groups(GpuKernel kernel, int width, int height)
        => kernel.Reduction is { } sum ? (sum.Groups((uint)width), 1u)
            : (((uint)width + kernel.GroupWidth - 1) / kernel.GroupWidth,
               ((uint)height + kernel.LocalSizeY - 1) / kernel.LocalSizeY);

    private void ValidateDispatch(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms, ReadOnlySpan<GpuBuffer> buffers)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (kernel.LogicalGroupWidth > kernel.LocalSizeX || kernel.LocalSizeX == 0 || kernel.LocalSizeY == 0 ||
            (ulong)kernel.LocalSizeX * kernel.LocalSizeY > _limits.MaxComputeWorkGroupInvocations ||
            kernel.LocalSizeX > _limits.MaxComputeWorkGroupSize[0] || kernel.LocalSizeY > _limits.MaxComputeWorkGroupSize[1])
        {
            throw new NotSupportedException("Unsupported compute workgroup dimensions.");
        }

        if (kernel.RequiresInt64 && !SupportsInt64)
            throw new NotSupportedException("This kernel requires shaderInt64.");
        if (kernel.RequiresFloat64 && !SupportsFloat64)
            throw new NotSupportedException("This kernel requires shaderFloat64.");
        if (kernel.Bindings > Math.Min(_limits.MaxPerStageDescriptorStorageBuffers, _limits.MaxDescriptorSetStorageBuffers))
            throw new NotSupportedException("Kernel exceeds the device storage buffer limit.");
        if (kernel.ScatterOutput >= 0 && (kernel.ScatterOutput >= buffers.Length ||
            kernel.Reduction != null || kernel.Uniforms >= 32 || kernel.Bindings > 32))
        {
            throw new ArgumentException("Invalid scatter layout.");
        }

        if (buffers.Length != kernel.UserBindings || buffers.Length is < 1 or > 32 ||
            uniforms.Length != kernel.Uniforms || uniforms.Length is < 1 or > 32)
        {
            throw new ArgumentException("Invalid kernel bindings or push constants.");
        }

        if (kernel.OrderedStream && (width != 1 || height != 1 || uniforms.Length < 2 || uniforms[^2] > int.MaxValue))
            throw new ArgumentException("Invalid ordered stream domain.");
        int extent = kernel.OrderedStream ? (int)uniforms[^2] : width;
        for (int i = 0; i < buffers.Length; i++)
        {
            var buffer = buffers[i];
            Validate(buffer);
            // Even an empty stream writes its initial accumulator. All other
            // bindings are accessed only inside the loop.
            if (kernel.OrderedStream && i == buffers.Length - 1 && buffer.Length < 1)
                throw new ArgumentException("The stream needs one result element.");
            if (kernel.CustomBounds)
                continue;
            if (kernel.Reduction?.Output == i)
            {
                if (buffer.Length < kernel.Reduction.Results)
                    throw new ArgumentException("Reduction output is too small.");
                for (int j = 0; j < buffers.Length; j++)
                {
                    if (i != j && buffers[j] == buffer)
                        throw new ArgumentException("Reduction output cannot alias an input.");
                }

                continue;
            }

            if (kernel.ScatterOutput == i || (kernel.AtomicBindings & (1 << i)) != 0)
            {
                if (buffer.Length == 0 && extent > 0 && height > 0)
                    throw new ArgumentException("A scatter, atomic or offset destination cannot be empty.");
                for (int j = 0; j < buffers.Length; j++)
                {
                    if (j != i && buffers[j] == buffer)
                        throw new ArgumentException("A scatter, atomic or offset destination cannot alias other buffers.");
                }

                continue;
            }

            if ((kernel.Gathers & (1 << i)) != 0)
            {
                if ((kernel.LinearBindings & (1 << i)) != 0 && buffer.Length < (long)extent * height)
                    throw new ArgumentException("A linear read requires the entire iteration domain.");
                if (buffer.Length == 0 && extent > 0 && height > 0)
                    throw new ArgumentException("A gather requires a nonempty table.");
                for (int j = 0; j < buffers.Length; j++)
                {
                    if ((kernel.Writes & (1 << j)) != 0 && buffers[j] == buffer)
                        throw new ArgumentException("A gather table cannot alias a writable buffer.");
                }

                continue;
            }

            if (buffer.Length < (long)extent * height)
                throw new ArgumentException("GPU buffer is smaller than the iteration domain.");
        }

        if (kernel.Reduction == null && (width == 0 || height == 0))
            return;

        var (x, y) = Groups(kernel, width, height);
        if (x > _limits.MaxComputeWorkGroupCount[0] || y > _limits.MaxComputeWorkGroupCount[1])
            throw new ArgumentOutOfRangeException(nameof(width), "Dispatch exceeds Vulkan workgroup limits.");
        // Grow scratch before recording the batch. Replacing buffers during recording would
        // invalidate commands that already reference the previous allocation.
        if (kernel.ScatterOutput >= 0)
            EnsureScratch(ref _tickets, buffers[kernel.ScatterOutput].Length);
        if (kernel.Reduction is { } sum && x > 1)
        {
            EnsureScratch(ref _scratchA, checked((int)x * sum.WordsPerElement));
            uint next = sum.Groups(x);
            if (next > 1)
                EnsureScratch(ref _scratchB, checked((int)next * sum.WordsPerElement));
        }
    }

    private void EnsureScratch<T>(ref GpuBuffer<T>? scratch, int length) where T : unmanaged
    {
        if (scratch != null && scratch.Length >= length)
            return;
        var next = Allocate<T>(length);
        scratch?.Dispose();
        scratch = next;
    }

    private void Record(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms, ReadOnlySpan<GpuBuffer> buffers)
    {
        if (kernel.Reduction == null && (width == 0 || height == 0))
            return;
        var (x, y) = Groups(kernel, width, height);
        if (kernel.ScatterOutput >= 0)
        {
            Span<uint> constants = stackalloc uint[uniforms.Length + 1];
            uniforms.CopyTo(constants);
            GpuBuffer[] bindings = [.. buffers, _tickets!];
            BatchBarrier();
            _vk.CmdFillBuffer(Commands, _tickets!.Storage.Buffer, 0, (ulong)buffers[kernel.ScatterOutput].Length * 4, 0);
            BatchBarrier();
            constants[^1] = 0;
            RecordPass(kernel, x, y, constants, bindings);
            ComputeBarrier();
            constants[^1] = 1;
            RecordPass(kernel, x, y, constants, bindings);
            return;
        }

        if (kernel.Reduction is not { } sum)
        {
            RecordPass(kernel, x, y, uniforms, buffers);
            return;
        }

        Span<uint> args = stackalloc uint[uniforms.Length + 1];
        uniforms.CopyTo(args);
        args[^1] = 0;
        // A widening reduction needs a distinct binding with the accumulator type.
        int input = sum.Input < 0 ? buffers.Length : sum.Input;
        GpuBuffer[] pass = sum.Input < 0 ? [.. buffers, buffers[sum.Output]] : [.. buffers];
        bool useA = true;
        while (true)
        {
            pass[sum.Output] = x == 1 ? buffers[sum.Output] : useA ? _scratchA! : _scratchB!;
            RecordPass(kernel, x, 1, args, pass);
            if (x == 1)
                return;

            ComputeBarrier();
            pass[input] = pass[sum.Output];
            args[sum.Count] = x;
            args[^1] = 1;
            x = sum.Groups(x);
            useA = !useA;
        }
    }

    private void RecordPass(GpuKernel kernel, uint x, uint y, ReadOnlySpan<uint> uniforms, ReadOnlySpan<GpuBuffer> buffers,
        GpuBuffer<uint>? indirect = null, int wordOffset = 0)
    {
        if (!_pipelines.TryGetValue(kernel, out var p))
            _pipelines.Add(kernel, p = CreatePipeline(kernel));

        var set = GetSet(p, kernel);
        var infos = stackalloc DescriptorBufferInfo[buffers.Length];
        var writes = stackalloc WriteDescriptorSet[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
        {
            var storage = buffers[i].Storage;
            infos[i] = new DescriptorBufferInfo { Buffer = storage.Buffer, Range = (ulong)storage.Bytes };
            writes[i] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet,
                DstSet = set,
                DstBinding = (uint)i,
                DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer,
                PBufferInfo = infos + i
            };
        }

        _vk.UpdateDescriptorSets(_device, (uint)buffers.Length, writes, 0, null);
        _vk.CmdBindPipeline(Commands, PipelineBindPoint.Compute, p._pipeline);
        _vk.CmdBindDescriptorSets(Commands, PipelineBindPoint.Compute, p._layout, 0, 1, &set, 0, null);
        fixed (uint* data = uniforms)
            _vk.CmdPushConstants(Commands, p._layout, ShaderStageFlags.ComputeBit, 0, (uint)uniforms.Length * 4, data);
        if (indirect == null)
            _vk.CmdDispatch(Commands, x, y, 1);
        else
            _vk.CmdDispatchIndirect(Commands, indirect.Storage.Buffer, (ulong)wordOffset * 4);
    }

    private sealed class DescriptorBank
    {
        internal readonly List<(DescriptorPool Pool, DescriptorSet Set)> Sets = [];
        internal int _used;
        internal void Reset() => _used = 0;
    }

    // A set cannot be rewritten while another recorded dispatch still references it.
    // Reuse the high-water mark across submissions once the previous submission has completed.
    private DescriptorSet GetSet(ComputePipeline p, GpuKernel kernel)
    {
        var bank = p.Descriptors[_current.Index] ??= new DescriptorBank();
        if (bank._used < bank.Sets.Count)
            return bank.Sets[bank._used++].Set;

        DescriptorPool pool = default;
        try
        {
            var size = new DescriptorPoolSize { Type = DescriptorType.StorageBuffer, DescriptorCount = (uint)kernel.Bindings };
            var poolInfo = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo,
                MaxSets = 1,
                PoolSizeCount = 1,
                PPoolSizes = &size
            };
            Check(_vk.CreateDescriptorPool(_device, in poolInfo, null, out pool));
            var layout = p._setLayout;
            var alloc = new DescriptorSetAllocateInfo
            {
                SType = StructureType.DescriptorSetAllocateInfo,
                DescriptorPool = pool,
                DescriptorSetCount = 1,
                PSetLayouts = &layout
            };
            Check(_vk.AllocateDescriptorSets(_device, in alloc, out var set));

            bank.Sets.Add((pool, set));
            bank._used++;
            return set;
        }
        catch
        {
            _vk.DestroyDescriptorPool(_device, pool, null);
            throw;
        }
    }

    private ComputePipeline CreatePipeline(GpuKernel kernel)
    {
        var p = new ComputePipeline();
        ShaderModule module = default;
        try
        {
            var bindings = stackalloc DescriptorSetLayoutBinding[kernel.Bindings];
            for (uint i = 0; i < kernel.Bindings; i++)
            {
                bindings[i] = new DescriptorSetLayoutBinding
                {
                    Binding = i,
                    DescriptorType = DescriptorType.StorageBuffer,
                    DescriptorCount = 1,
                    StageFlags = ShaderStageFlags.ComputeBit
                };
            }

            var setInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = (uint)kernel.Bindings,
                PBindings = bindings
            };
            Check(_vk.CreateDescriptorSetLayout(_device, in setInfo, null, out p._setLayout));
            var layout = p._setLayout;
            var range = new PushConstantRange { Size = (uint)(kernel.Uniforms + (kernel.Reduction == null && kernel.ScatterOutput < 0 ? 0 : 1)) * 4, StageFlags = ShaderStageFlags.ComputeBit };
            var layoutInfo = new PipelineLayoutCreateInfo
            {
                SType = StructureType.PipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                PSetLayouts = &layout,
                PushConstantRangeCount = 1,
                PPushConstantRanges = &range
            };
            Check(_vk.CreatePipelineLayout(_device, in layoutInfo, null, out p._layout));
            bool full = FullSubgroups32Enabled && kernel.LocalSizeX % 32 == 0 && kernel.LocalSizeY == 1 &&
                !kernel.FullSubgroupVariant.IsEmpty;
            var spirv = full ? kernel.FullSubgroupVariant.Span :
                SubgroupShuffle32Enabled && !kernel.ShuffleVariant.IsEmpty
                ? kernel.ShuffleVariant.Span : kernel.SelectSpirv(SubgroupArithmeticEnabled);
            fixed (uint* words = spirv)
            {
                var shader = new ShaderModuleCreateInfo
                {
                    SType = StructureType.ShaderModuleCreateInfo,
                    CodeSize = (nuint)spirv.Length * 4,
                    PCode = words
                };
                Check(_vk.CreateShaderModule(_device, in shader, null, out module));
            }

            fixed (byte* name = "main"u8)
            {
                var info = new ComputePipelineCreateInfo
                {
                    SType = StructureType.ComputePipelineCreateInfo,
                    Layout = p._layout,
                    Stage = new PipelineShaderStageCreateInfo
                    {
                        SType = StructureType.PipelineShaderStageCreateInfo,
                        Flags = full ? PipelineShaderStageCreateFlags.RequireFullSubgroupsBit : 0,
                        Module = module,
                        Stage = ShaderStageFlags.ComputeBit,
                        PName = name
                    }
                };
                Check(_vk.CreateComputePipelines(_device, default, 1, &info, null, out p._pipeline));
            }

            return p;
        }
        catch
        {
            Destroy(p);
            throw;
        }
        finally { _vk.DestroyShaderModule(_device, module, null); }
    }

    private void Destroy(ComputePipeline p)
    {
        _vk.DestroyPipeline(_device, p._pipeline, null);
        _vk.DestroyPipelineLayout(_device, p._layout, null);
        foreach (var bank in p.Descriptors)
        {
            if (bank == null)
                continue;
            foreach (var (pool, _) in bank.Sets)
                _vk.DestroyDescriptorPool(_device, pool, null);
        }

        _vk.DestroyDescriptorSetLayout(_device, p._setLayout, null);
    }
}
