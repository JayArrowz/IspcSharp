using System.Collections.Generic;
using IspcSharp.Generators.Models;

namespace IspcSharp.Generators.Spirv;

// SPIR-V 1.6 core instruction numbers used by the Vulkan 1.3 backend.
internal enum Op : uint
{
    ExtInstImport = 11, ExtInst = 12, MemoryModel = 14, EntryPoint = 15, ExecutionMode = 16,
    Capability = 17, TypeVoid = 19, TypeBool = 20, TypeInt = 21, TypeFloat = 22, TypeVector = 23,
    TypeArray = 28, TypeRuntimeArray = 29, TypeStruct = 30, TypePointer = 32, TypeFunction = 33,
    ConstantTrue = 41, ConstantFalse = 42, Constant = 43, ConstantComposite = 44, Function = 54, FunctionEnd = 56,
    Variable = 59, Load = 61, Store = 62, AccessChain = 65, ArrayLength = 68, Decorate = 71, MemberDecorate = 72,
    CompositeConstruct = 80, CompositeExtract = 81, ConvertFToU = 109, ConvertFToS = 110,
    ConvertSToF = 111, ConvertUToF = 112, UConvert = 113, SConvert = 114, FConvert = 115, QuantizeToF16 = 116, Bitcast = 124, SNegate = 126, FNegate = 127,
    IAdd = 128, FAdd = 129, ISub = 130, FSub = 131, IMul = 132, FMul = 133, UDiv = 134, SDiv = 135, FDiv = 136, UMod = 137, SRem = 138, FRem = 140,
    UGreaterThan = 172, UGreaterThanEqual = 174, ULessThan = 176, ULessThanEqual = 178, ShiftRightLogical = 194,
    BitReverse = 204, BitCount = 205, AtomicExchange = 229, AtomicCompareExchange = 230, AtomicIAdd = 234, AtomicSMin = 236, AtomicSMax = 238, AtomicOr = 241,
    IsNan = 156, IsInf = 157, LogicalEqual = 164, LogicalNotEqual = 165, LogicalOr = 166, LogicalAnd = 167,
    LogicalNot = 168, Select = 169, IEqual = 170, INotEqual = 171, SGreaterThan = 173,
    SGreaterThanEqual = 175, SLessThan = 177, SLessThanEqual = 179, FOrdEqual = 180,
    FUnordNotEqual = 183, FOrdLessThan = 184, FOrdGreaterThan = 186, FOrdLessThanEqual = 188,
    FOrdGreaterThanEqual = 190, ShiftRightArithmetic = 195, ShiftLeftLogical = 196,
    BitwiseOr = 197, BitwiseXor = 198, BitwiseAnd = 199, Not = 200, ControlBarrier = 224, LoopMerge = 246,
    SelectionMerge = 247, Label = 248, Branch = 249, BranchConditional = 250, Return = 253,
    GroupNonUniformShuffle = 345, GroupNonUniformIAdd = 349, GroupNonUniformFAdd = 350, CopyLogical = 400
}

/// <summary>Emit separate logical sections so declarations can be discovered while lowering the body.</summary>
internal sealed partial class SpirvModule
{
    private readonly List<uint> _header = [0x07230203, 0x00010600, 0, 0, 0];
    private readonly List<uint> _interfaces = [];
    private readonly uint _main;
    private readonly uint _sizeX;
    private readonly uint _sizeY;
    private readonly bool _subgroups;
    private readonly List<uint> _annotations = [];
    private readonly List<uint> _types = [];
    private readonly List<uint> _locals = [];
    private readonly List<uint> _body = [];
    private readonly Dictionary<(uint, uint), uint> _pointers = [];
    private readonly Dictionary<(uint, ulong), uint> _constants = [];
    private readonly Dictionary<uint, uint> _blocks = [];
    private uint _next = 1;
    private uint _long, _ulong, _double;
    private readonly List<uint> _capabilities = [];
    private readonly Dictionary<uint, uint> _strides = [];
    public bool RequiresInt64 => _long != 0 || _ulong != 0;
    public bool RequiresFloat64 => _double != 0;
    public uint Long => Wide(ref _long, Op.TypeInt, 1);
    public uint ULong => Wide(ref _ulong, Op.TypeInt, 0);
    public uint Double => Wide(ref _double, Op.TypeFloat, 0);
    public bool IsFloat(uint type) => type == Float || type == _double;
    public bool IsUnsigned(uint type) => type == UInt || type == _ulong;
    public bool IsWide(uint type) => type != 0 && (type == _long || type == _ulong || type == _double);

    private uint Wide(ref uint id, Op op, uint sign)
    {
        if (id == 0)
        {
            if (op == Op.TypeFloat || !RequiresInt64)
                Write(_capabilities, Op.Capability, op == Op.TypeFloat ? 10u : 11u);
            id = op == Op.TypeFloat ? Declare(op, 64) : Declare(op, 64, sign);
        }

        return id;
    }

    private readonly Dictionary<uint, uint> _storageTypes = [];
    public uint StorageType(uint type) => _storageTypes.TryGetValue(type, out uint layout) ? layout : type;

    public uint UIntPair => field == 0 ? field = Declare(Op.TypeVector, UInt, 2) : field;

    public uint LogicalStructure(uint[] fields) => Declare(Op.TypeStruct, fields);

    public uint Structure(uint[] fields)
    {
        uint type = Declare(Op.TypeStruct, fields);
        for (uint i = 0; i < fields.Length; i++)
            Write(_annotations, Op.MemberDecorate, type, i, 35, i * 4);
        _strides.Add(type, (uint)fields.Length * 4);
        uint logical = Declare(Op.TypeStruct, fields);
        _storageTypes.Add(logical, type);
        return logical;
    }

    public uint Field(uint type, uint variable, uint field, bool buffer)
        => Result(Op.AccessChain, Pointer(buffer ? 12u : 7u, type), variable, Constant(Int, field));

    public uint UInt { get; }
    public uint Int { get; }
    public uint Float { get; }
    public uint Bool { get; }
    public uint Math { get; }
    public uint X { get; }
    public uint Y { get; }
    public uint GroupsX { get; }

    public uint Id() => _next++;

    private static void Write(List<uint> section, Op op, params uint[] operands)
    {
        section.Add(((uint)(operands.Length + 1) << 16) | (uint)op);
        section.AddRange(operands);
    }

    public void Emit(Op op, params uint[] operands) => Write(_body, op, operands);

    public uint Result(Op op, uint type, params uint[] operands)
    {
        uint result = Id();
        if (op is Op.FAdd or Op.FSub or Op.FMul)
            Write(_annotations, Op.Decorate, result, 42); // NoContraction, preserve separate C# operations
        Emit(op, [type, result, .. operands]);
        return result;
    }

    private uint Declare(Op op, params uint[] operands)
    {
        uint id = Id();
        Write(_types, op, [id, .. operands]);
        return id;
    }

    // SPIR-V 1.4+ requires all referenced global variables in the entry point interface.
    private uint Global(uint storage, uint type)
    {
        uint variable = Id();
        Write(_types, Op.Variable, Pointer(storage, type), variable, storage);
        _interfaces.Add(variable);
        return variable;
    }

    private uint BuiltIn(uint type, uint decoration)
    {
        uint variable = Global(1, type); // Input
        Write(_annotations, Op.Decorate, variable, 11, decoration);
        return Result(Op.Load, type, variable);
    }

    public SpirvModule(bool twoDimensional, bool reduction, bool subgroups, uint localSize = 0, bool rows = false)
    {
        _sizeX = localSize != 0 ? localSize : twoDimensional ? 8u : GpuSum.Lanes;
        _sizeY = twoDimensional && !rows ? _sizeX : 1u;
        _subgroups = subgroups;
        Write(_header, Op.Capability, 1); // Shader
        if (subgroups)
        {
            Write(_header, Op.Capability, 61); // GroupNonUniform
            if (rows)
                Write(_header, Op.Capability, 65); // GroupNonUniformShuffle
            Write(_header, Op.Capability, 63); // GroupNonUniformArithmetic
        }

        Math = Id();
        Write(_header, Op.ExtInstImport, Math, 0x4c534c47, 0x6474732e, 0x3035342e, 0); // GLSL.std.450
        Write(_header, Op.MemoryModel, 0, 1); // Logical, GLSL450
        _main = Id();
        Int = Declare(Op.TypeInt, 32, 1);
        Float = Declare(Op.TypeFloat, 32);
        Bool = Declare(Op.TypeBool);
        UInt = Declare(Op.TypeInt, 32, 0);
        uint vector = Declare(Op.TypeVector, UInt, 3);
        uint empty = Declare(Op.TypeVoid);
        uint signature = Declare(Op.TypeFunction, empty);
        Write(_locals, Op.Function, empty, _main, 0, signature);
        Write(_locals, Op.Label, Id());
        uint global = BuiltIn(vector, 28); // GlobalInvocationId
        X = Result(Op.Bitcast, Int, Result(Op.CompositeExtract, UInt, global, 0));
        if (reduction)
            GroupsX = Result(Op.Bitcast, Int, Result(Op.CompositeExtract, UInt, BuiltIn(vector, 24), 0)); // NumWorkgroups
        if (twoDimensional)
            Y = Result(Op.Bitcast, Int, Result(Op.CompositeExtract, UInt, global, 1));
    }

    // Subgroup lane order need not equal LocalInvocationIndex.
    internal uint SubgroupIndex()
    {
        uint id = BuiltIn(UInt, 40), lane = BuiltIn(UInt, 41);
        return Result(Op.Bitcast, Int, Result(Op.IAdd, UInt, lane, Result(Op.IMul, UInt, id, Constant(UInt, 32))));
    }

    public uint[] Finish()
    {
        Emit(Op.Return);
        Emit(Op.FunctionEnd);
        Write(_header, Op.EntryPoint, [5, _main, 0x6e69616d, 0, .. _interfaces]);
        Write(_header, Op.ExecutionMode, _main, 17, _sizeX, _sizeY, 1);
        _header.InsertRange(5, _capabilities);
        _header[3] = _next;
        return [.. _header, .. _annotations, .. _types, .. _locals, .. _body];
    }

    public uint Constant(uint type, ulong bits)
    {
        if (!_constants.TryGetValue((type, bits), out uint id))
        {
            _constants.Add((type, bits), id = Id());
            if (type == Bool)
                Write(_types, bits == 0 ? Op.ConstantFalse : Op.ConstantTrue, type, id);
            else if (IsWide(type))
                Write(_types, Op.Constant, type, id, (uint)bits, (uint)(bits >> 32));
            else
                Write(_types, Op.Constant, type, id, (uint)bits);
        }

        return id;
    }

    private uint Pointer(uint storage, uint type)
    {
        if (!_pointers.TryGetValue((storage, type), out uint id))
            _pointers.Add((storage, type), id = Declare(Op.TypePointer, storage, type));
        return id;
    }

    // Base-2^24 digits of 1/(2*pi), with two leading zero limbs. The
    // largest finite double needs digit 46 including the guard digits.
    private uint _turns;
    public uint TurnDigit(uint index)
    {
        if (_turns == 0)
        {
            uint[] digits =
            [
            0x000000, 0x000000, 0x28be60, 0xdb9391, 0x054a7f, 0x09d5f4, 0x7d4d37, 0x7036d8,
            0xa5664f, 0x10e410, 0x7f9458, 0xeaf7ae, 0xf1586d, 0xc91b8e, 0x909374, 0xb80192,
            0x4bba82, 0x746487, 0x3f877a, 0xc72c4a, 0x69cfba, 0x208d7d, 0x4baed1, 0x213a67,
            0x1c09ad, 0x17df90, 0x4e6475, 0x8e60d4, 0xce7d27, 0x2117e2, 0xef7e4a, 0x0ec7fe,
            0x25fff7, 0x816603, 0xfbcbc4, 0x62d682, 0x9b47db, 0x4d9fb3, 0xc9f2c2, 0x6dd3d1,
            0x8fd9a7, 0x97fa8b, 0x5d49ee, 0xb1faf9, 0x7c5ecf, 0x41ce7d, 0xe294a4, 0xba9afe,
            ];
            uint type = Declare(Op.TypeArray, UInt, Constant(Int, (uint)digits.Length));
            uint initial = Id();
            Write(_types, Op.ConstantComposite, [type, initial, .. System.Array.ConvertAll(digits, d => Constant(UInt, d))]);
            _turns = Id();
            Write(_types, Op.Variable, Pointer(6, type), _turns, 6, initial); // Private
            _interfaces.Add(_turns);
        }

        uint address = Result(Op.AccessChain, Pointer(6, UInt), _turns, index);
        return Result(Op.ConvertUToF, Double, Result(Op.Load, UInt, address));
    }

    public uint Local(uint type)
    {
        uint id = Id();
        Write(_locals, Op.Variable, Pointer(7, type), id, 7); // Function
        return id;
    }

    public uint[] PushConstants(uint[] types)
    {
        uint block = Declare(Op.TypeStruct, types);
        Write(_annotations, Op.Decorate, block, 2); // Block
        uint variable = Global(9, block);
        uint offset = 0;
        uint[] values = new uint[types.Length];
        for (uint i = 0; i < types.Length; i++)
        {
            if (IsWide(types[i]))
                offset = (offset + 7) & ~7u;
            Write(_annotations, Op.MemberDecorate, block, i, 35, offset);
            offset += IsWide(types[i]) ? 8u : 4u;
            uint address = Result(Op.AccessChain, Pointer(9, types[i]), variable, Constant(Int, i));
            values[i] = Result(Op.Load, types[i], address);
        }

        return values;
    }

    public uint Buffer(uint type, uint binding)
    {
        type = StorageType(type);
        if (!_blocks.TryGetValue(type, out uint block))
        {
            uint array = Declare(Op.TypeRuntimeArray, type);
            Write(_annotations, Op.Decorate, array, 6, _strides.TryGetValue(type, out uint stride) ? stride : IsWide(type) ? 8u : 4u); // ArrayStride
            _blocks.Add(type, block = Declare(Op.TypeStruct, array));
            Write(_annotations, Op.Decorate, block, 2);
            Write(_annotations, Op.MemberDecorate, block, 0, 35, 0);
        }

        uint variable = Global(12, block); // StorageBuffer
        Write(_annotations, Op.Decorate, variable, 34, 0); // DescriptorSet
        Write(_annotations, Op.Decorate, variable, 33, binding);
        return variable;
    }

    public uint Element(uint type, uint variable, uint index)
        => Result(Op.AccessChain, Pointer(12, StorageType(type)), variable, Constant(Int, 0), index);

    public uint LoadElement(uint type, uint variable, uint index)
    {
        uint storage = StorageType(type);
        uint value = Result(Op.Load, storage, Element(type, variable, index));
        return storage == type ? value : Result(Op.CopyLogical, type, value);
    }

    // Select a valid address BEFORE loading. Non-empty table length is checked by the host.
    public uint Gather(uint type, uint variable, uint index)
    {
        uint length = Result(Op.Bitcast, Int, Result(Op.ArrayLength, UInt, variable, 0));
        uint zero = Constant(Int, 0);
        uint valid = Result(Op.LogicalAnd, Bool, Result(Op.SGreaterThanEqual, Bool, index, zero),
            Result(Op.SLessThan, Bool, index, length));
        uint safe = Result(Op.Select, Int, valid, index, zero);
        uint value = Result(Op.Load, type, Element(type, variable, safe));
        return Result(Op.Select, type, valid, value, Constant(type, 0));
    }

    public uint Combine(ReduceOp op, uint type, uint a, uint b)
    {
        if (op == ReduceOp.Add)
            return Result(IsFloat(type) ? Op.FAdd : Op.IAdd, type, a, b);
        uint instruction = IsFloat(type) ? 37u : IsUnsigned(type) ? 38u : 39u;
        return Result(Op.ExtInst, type, Math, op == ReduceOp.Min ? instruction : instruction + 3, a, b);
    }

    // Every lane reaches every workgroup barrier. Inactive lanes contribute zero.
    public void ReduceSum(uint accumulator, uint output, uint type, ReduceOp op, uint index)
    {
        uint array = Declare(Op.TypeArray, type, Constant(Int, GpuSum.Lanes));
        uint shared = Global(4, array); // Workgroup
        uint value = Result(Op.Load, type, accumulator);
        if (_subgroups)
            ReduceSubgroups(value, shared, output);
        else
            ReduceShared(value, shared, output, type, op, index);
    }

    internal void WorkgroupBarrier()
        => Emit(Op.ControlBarrier, Constant(UInt, 2), Constant(UInt, 2), Constant(UInt, 0x108)); // AcquireRelease | WorkgroupMemory

    private uint SharedSlot(uint shared, uint index)
        => Result(Op.AccessChain, Pointer(4, Float), shared, index);

    private void ReduceShared(uint value, uint shared, uint output, uint type, ReduceOp op, uint index)
    {
        uint lane = Result(Op.BitwiseAnd, Int, X, Constant(Int, GpuSum.Lanes - 1));
        uint slot = Result(Op.AccessChain, Pointer(4, type), shared, lane);
        Emit(Op.Store, slot, value);
        for (uint stride = GpuSum.Lanes / 2; stride > 0; stride >>= 1)
        {
            WorkgroupBarrier();
            uint offset = Constant(Int, stride);
            uint active = Result(Op.SLessThan, Bool, lane, offset);
            uint add = Id(), merge = Id();
            Emit(Op.SelectionMerge, merge, 0);
            Emit(Op.BranchConditional, active, add, merge);
            Emit(Op.Label, add);
            uint other = Result(Op.AccessChain, Pointer(4, type), shared, Result(Op.IAdd, Int, lane, offset));
            Emit(Op.Store, slot, Combine(op, type, Result(Op.Load, type, slot), Result(Op.Load, type, other)));
            Emit(Op.Branch, merge);
            Emit(Op.Label, merge);
        }

        StoreGroupSum(output, Result(Op.IEqual, Bool, lane, Constant(Int, 0)), Result(Op.Load, type, slot), type, index);
    }

    private void ReduceSubgroups(uint value, uint shared, uint output)
    {
        uint scope = Constant(UInt, 3); // Subgroup
        uint id = BuiltIn(Int, 40); // SubgroupId
        uint lane = BuiltIn(Int, 41); // SubgroupLocalInvocationId
        uint size = BuiltIn(Int, 36); // SubgroupSize
        uint count = BuiltIn(Int, 38); // NumSubgroups
        uint zero = Constant(Int, 0);
        // SPIR-V 1.6 launches full subgroups here because the 128-wide
        // workgroup is a multiple of every Vulkan subgroup size.
        uint leader = Result(Op.IEqual, Bool, lane, zero);
        uint partial = Result(Op.GroupNonUniformFAdd, Float, scope, 0, value); // Reduce
        uint publish = Id(), sync = Id();
        Emit(Op.SelectionMerge, sync, 0);
        Emit(Op.BranchConditional, leader, publish, sync);
        Emit(Op.Label, publish);
        Emit(Op.Store, SharedSlot(shared, id), partial);
        Emit(Op.Branch, sync);
        Emit(Op.Label, sync);
        WorkgroupBarrier();

        // Only subgroup zero reads partials. Start other subgroups at the
        // loop bound so the entire workgroup reconverges before the second add.
        uint first = Result(Op.IEqual, Bool, id, zero);
        uint sum = Local(Float), cursor = Local(Int);
        Emit(Op.Store, sum, Constant(Float, 0));
        Emit(Op.Store, cursor, Result(Op.Select, Int, first, lane, count));

        // Narrow subgroups can have more partials than lanes.
        uint header = Id(), add = Id(), repeat = Id(), finish = Id();
        Emit(Op.Branch, header);
        Emit(Op.Label, header);
        uint index = Result(Op.Load, Int, cursor);
        uint active = Result(Op.SLessThan, Bool, index, count);
        Emit(Op.LoopMerge, finish, repeat, 0);
        Emit(Op.BranchConditional, active, add, finish);
        Emit(Op.Label, add);
        uint term = Result(Op.Load, Float, SharedSlot(shared, index));
        Emit(Op.Store, sum, Result(Op.FAdd, Float, Result(Op.Load, Float, sum), term));
        Emit(Op.Branch, repeat);
        Emit(Op.Label, repeat);
        Emit(Op.Store, cursor, Result(Op.IAdd, Int, index, size));
        Emit(Op.Branch, header);
        Emit(Op.Label, finish);
        uint total = Result(Op.GroupNonUniformFAdd, Float, scope, 0, Result(Op.Load, Float, sum));
        StoreGroupSum(output, Result(Op.LogicalAnd, Bool, first, leader), total, Float, 0);
    }

    public System.Action<uint>? StoreReducedValue { get; set; }

    private void StoreGroupSum(uint output, uint leader, uint total, uint type, uint index)
    {
        uint store = Id(), end = Id();
        Emit(Op.SelectionMerge, end, 0);
        Emit(Op.BranchConditional, leader, store, end);
        Emit(Op.Label, store);
        uint group = Result(Op.ShiftRightArithmetic, Int, X, Constant(Int, GpuSum.LaneBits));
        if (StoreReducedValue != null)
            StoreReducedValue(total);
        else
            Emit(Op.Store, Element(type, output, index == 0 ? group : Constant(Int, index)), total);
        Emit(Op.Branch, end);
        Emit(Op.Label, end);
    }
}
