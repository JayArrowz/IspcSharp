using System;
using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

/// <summary>Emit independent scalar iterations and grid-stride reductions.</summary>
internal sealed partial class SpirvEmitter(KernelIr ir, Compilation compilation, Action<Diagnostic>? report,
    GpuSum? reduction, bool hasStart, bool subgroups = false, GpuFilter? filter = null)
{
    private readonly SpirvModule _m = new(ir.Is2D && reduction == null, reduction != null, subgroups,
        ir.Plan.Manual?.GroupSize ?? 0u, ir.Plan.Manual != null);
    private readonly HashSet<ILocalSymbol> _linearIndices = new(SymbolEqualityComparer.Default);
    private uint _count, _second, _start;
    private uint _winners, _scatterPass;
    public int ScatterOutput { get; private set; } = -1;
    public int Atomics { get; private set; }
    private readonly Dictionary<string, uint> _values = [];
    private readonly Dictionary<IFieldSymbol, uint> _staticFields = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<string, (uint Variable, int Bit)> _bindings = [];
    private readonly Dictionary<IParameterSymbol, uint> _arguments = new(SymbolEqualityComparer.Default);
    private readonly HashSet<IMethodSymbol> _active = new(SymbolEqualityComparer.Default);
    private readonly HashSet<ILocalSymbol> _uniformLocals = new(SymbolEqualityComparer.Default);
    private uint _index;
    private bool _terminated;
    private readonly Stack<(uint Exit, uint Next)> _loops = [];
    public int Gathers { get; private set; }
    public int Writes { get; private set; }
    private readonly Dictionary<ILocalSymbol, uint> _locals = new(SymbolEqualityComparer.Default);

    public uint[] Compile(IParameterSymbol[] buffers, IParameterSymbol[] uniforms, IFieldSymbol[] captures, IOperation[] statements)
    {
        var writes = ir.Plan.Effects.Writes;
        if (!ir.Is2D && reduction == null && filter == null && writes.Count == 1 &&
            writes[0] is
            {
                Index: IndexKind.Indirect, IndexType: SpecialType.System_Int32 or SpecialType.System_UInt32
                or SpecialType.System_Int64 or SpecialType.System_UInt64
            } write)
        {
            ScatterOutput = Array.FindIndex(buffers, b => b.Ordinal == write.Parameter);
        }

        if (ir.Plan.Manual is { Scatter: >= 0 } manual)
            ScatterOutput = Array.FindIndex(buffers, b => b.Ordinal == manual.Scatter);
        var types = GpuTypes.Uniforms(uniforms, captures).Select(p => TypeId(p.Type)).ToList();
        int position = types.Count;
        types.Add(_m.Int);
        if (ir.Is2D)
            types.Add(_m.Int);
        if (hasStart)
            types.Add(_m.Int);
        if (ir.Plan.Manual != null)
            types.Add(_m.Int);
        if (reduction != null || ScatterOutput >= 0)
            types.Add(_m.Int);
        uint[] constants = _m.PushConstants([.. types]);
        int cursor = 0;
        foreach (var uniform in uniforms)
        {
            var fields = GpuTypes.Components(uniform.Type, "").ToArray();
            _values[uniform.Name] = fields.Length == 0 ? constants[cursor++]
                : _m.Result(Op.CompositeConstruct, TypeId(uniform.Type), [.. fields.Select(_ => constants[cursor++])]);
        }

        foreach (var capture in captures)
            _staticFields.Add(capture, constants[cursor++]);
        _count = constants[position++];
        if (ir.Is2D)
            _second = constants[position++];
        if (hasStart)
            _start = constants[position++];
        for (uint i = 0; i < buffers.Length; i++)
        {
            _bindings[buffers[i].Name] = (Bind(buffers[i], i), 1 << (int)i);
        }

        if (reduction != null)
        {
            EmitSum(buffers, statements, reduction, constants[position]);
            return _m.Finish();
        }

        if (ir.Plan.Manual != null)
            _gangWidth = constants[position++];
        if (ScatterOutput >= 0)
        {
            _scatterPass = constants[position];
            _winners = _m.Buffer(_m.Int, (uint)buffers.Length);
        }

        if (ir.Plan.Manual != null)
        {
            var entry = (IInvocationOperation)statements[0];
            if (ir.Plan.Manual.Ordered)
            {
                uint output = _m.Buffer(_m.Int, (uint)buffers.Length);
                Writes |= 1 << buffers.Length;
                Atomics |= 1 << buffers.Length;
                for (int i = 1; i < statements.Length - 1; i++)
                    Statement(statements[i]);
                uint cursorSlot = NewLocal(_m.Int, I(0));
                Loop(null, entry, () =>
                {
                    uint remaining = Sub(_count, _gangBase);
                    _m.Emit(Op.Store, cursorSlot, Select(_m.Int, Less(remaining, _gangWidth), _count, Add(_gangBase, _gangWidth)));
                }, cursorSlot);
                var result = (IReturnOperation)statements[statements.Length - 1];
                uint value = Value(result.ReturnedValue!);
                Branch(Equal(_m.X, I(0)), () => _m.Emit(Op.Store, _m.Element(_m.Int, output, I(0)), value), () => { });
            }
            else
            {
                ManualBody(entry);
            }

            return _m.Finish();
        }

        _values[ir.X] = _index = _m.X;
        uint inside = _m.Result(Op.SLessThan, _m.Bool, _m.X, _count);
        uint flags = filter == null ? 0 : _m.Buffer(_m.Int, (uint)buffers.Length);
        if (hasStart && filter != null)
        {
            Branch(inside, () => _m.Emit(Op.Store, _m.Element(_m.Int, flags, _index), _m.Constant(_m.Int, 0)), () => { });
        }

        if (hasStart)
            inside = _m.Result(Op.LogicalAnd, _m.Bool, inside, _m.Result(Op.SGreaterThanEqual, _m.Bool, _m.X, _start));
        if (ir.Is2D)
        {
            _values[ir.Y] = _m.Y;
            uint validY = _m.Result(Op.SLessThan, _m.Bool, _m.Y, _second);
            inside = _m.Result(Op.LogicalAnd, _m.Bool, inside, validY);
            uint row = _m.Result(Op.IMul, _m.Int, _m.Y, _count);
            _index = _m.Result(Op.IAdd, _m.Int, row, _m.X);
        }

        uint start = _m.Id(), end = _m.Id();
        _m.Emit(Op.SelectionMerge, end, 0);
        _m.Emit(Op.BranchConditional, inside, start, end);
        _m.Emit(Op.Label, start);
        if (filter == null)
        {
            if (ir.Plan.Rows != null && ir.Loop.Parent is BlockSyntax outer)
            {
                var model = compilation.GetSemanticModel(outer.SyntaxTree);
                foreach (var declaration in outer.Statements.OfType<LocalDeclarationStatementSyntax>())
                    Statement(model.GetOperation(declaration)!);
            }

            foreach (var statement in statements)
                Statement(statement);
        }
        else
        {
            uint selected = Value(filter.Predicate);
            _m.Emit(Op.Store, _m.Element(_m.Int, flags, _index),
                _m.Result(Op.Select, _m.Int, selected, _m.Constant(_m.Int, 1), _m.Constant(_m.Int, 0)));
            var (destination, bit) = _bindings[buffers[filter.Output].Name];
            Writes = bit | (1 << buffers.Length);
            Branch(selected, () => _m.Emit(Op.Store, _m.Element(TypeId(filter.Value.Type), destination, _index),
                Value(filter.Value)), () => { });
        }

        if (ScatterOutput >= 0 && (Writes != (1 << ScatterOutput) || Atomics != 0))
            throw new GpuProblem(GpuRules.Race, "Scatter requires a single isolated destination.");
        if (!_terminated)
            _m.Emit(Op.Branch, end);
        _m.Emit(Op.Label, end);
        return _m.Finish();
    }

    private void EmitSum(IParameterSymbol[] buffers, IOperation[] statements, GpuSum sum, uint pass)
    {
        foreach (var term in sum.Terms)
        {
            uint id = TypeId(term.Symbol.Type);
            uint accumulator = _m.Local(id);
            _locals.Add(term.Symbol, accumulator);
            uint seed = Value(term.Seed);
            if (term.Op == ReduceOp.Add && term.Seed.ConstantValue is not { HasValue: true, Value: 0 or 0f or 0L or 0d or 0u or 0ul })
            {
                // A sum seed occurs exactly once, including empty domains.
                uint zero = _m.Constant(_m.Int, 0);
                uint firstLane = _m.Result(Op.IEqual, _m.Bool, _m.X, zero);
                uint original = _m.Result(Op.IEqual, _m.Bool, pass, zero);
                seed = _m.Result(Op.Select, id, _m.Result(Op.LogicalAnd, _m.Bool, firstLane, original), seed, _m.Constant(id, 0));
            }

            _m.Emit(Op.Store, accumulator, seed);
        }

        uint type = TypeId(sum.Terms[0].Symbol.Type);
        uint resultType = sum.Returns ? TypeId(sum.Final!.Type) : type;
        uint output = sum.Returns ? _m.Buffer(resultType, (uint)sum.Output) : _bindings[buffers[sum.Output].Name].Variable;
        uint input = sum.Input >= 0 ? _bindings[buffers[sum.Input].Name].Variable :
            _m.Buffer(type, (uint)(buffers.Length + (sum.Returns ? 1 : 0)));

        // Each row spans the entire dispatch. Adjacent invocations read adjacent elements.
        uint first = _m.Result(Op.IEqual, _m.Bool, pass, _m.Constant(_m.Int, 0));
        uint stride = _m.Result(Op.IMul, _m.Int, _m.GroupsX, _m.Constant(_m.Int, GpuSum.Lanes));
        uint cursor = _m.Local(_m.Int);
        uint initial = hasStart ? _m.Result(Op.Select, _m.Int, first,
            _m.Result(Op.IAdd, _m.Int, _m.X, _start), _m.X) : _m.X;
        _m.Emit(Op.Store, cursor, initial);
        uint header = _m.Id(), start = _m.Id(), repeat = _m.Id(), end = _m.Id();
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, header);
        _index = _m.Result(Op.Load, _m.Int, cursor);
        uint active = _m.Result(Op.ULessThan, _m.Bool, _index, _count);
        _m.Emit(Op.LoopMerge, end, repeat, 0);
        _m.Emit(Op.BranchConditional, active, start, end);
        _m.Emit(Op.Label, start);

        uint evaluate = _m.Id(), partial = _m.Id(), merge = _m.Id();
        _m.Emit(Op.SelectionMerge, merge, 0);
        _m.Emit(Op.BranchConditional, first, evaluate, partial);
        _m.Emit(Op.Label, evaluate);
        if (ir.Is2D)
        {
            _values[ir.X] = _m.Result(Op.SRem, _m.Int, _index, _second);
            _values[ir.Y] = _m.Result(Op.SDiv, _m.Int, _index, _second);
        }
        else
        {
            _values[ir.X] = _index;
        }

        foreach (var statement in statements)
            Statement(statement);
        Writes |= 1 << sum.Output;
        _m.Emit(Op.Branch, merge);
        _m.Emit(Op.Label, partial);
        uint value = _m.Result(Op.Load, type, _m.Element(type, input, _index));
        var primary = sum.Terms[0];
        uint slot = _locals[primary.Symbol];
        _m.Emit(Op.Store, slot, _m.Combine(primary.Op, type, _m.Result(Op.Load, type, slot), value));
        _m.Emit(Op.Branch, merge);
        _m.Emit(Op.Label, merge);
        _m.Emit(Op.Branch, repeat);
        _m.Emit(Op.Label, repeat);
        _m.Emit(Op.Store, cursor, _m.Result(Op.IAdd, _m.Int, _index, stride));
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, end);
        foreach (var term in sum.Terms)
        {
            // Struct results use one workgroup, whose lane zero receives each
            // accumulator. A scalar epilogue must skip intermediate passes.
            if (sum.Final is { } final && final is not ILocalReferenceOperation)
            {
                _m.StoreReducedValue = total =>
                {
                    _m.Emit(Op.Store, _locals[term.Symbol], total);
                    if (term != sum.Terms[sum.Terms.Length - 1])
                        return;
                    uint group = _m.Result(Op.ShiftRightArithmetic, _m.Int, _m.X, _m.Constant(_m.Int, GpuSum.LaneBits));
                    uint value = Value(final);
                    value = sum.Composite
                        ? _m.Result(Op.CopyLogical, _m.StorageType(resultType), value)
                        : _m.Result(Op.Select, type, _m.Result(Op.IEqual, _m.Bool, _m.GroupsX,
                            _m.Constant(_m.Int, 1)), value, total);

                    _m.Emit(Op.Store, _m.Element(resultType, output, group), value);
                };
            }

            _m.ReduceSum(_locals[term.Symbol], output, TypeId(term.Symbol.Type), term.Op, (uint)term.Slot);
        }
    }

    private static GpuProblem Unsupported(IOperation op)
        => new(GpuRules.Operation, $"Unsupported GPU operation '{op.Syntax}'.", op.Syntax.GetLocation());

    private uint PrefixXor(uint prefix, uint type)
    {
        for (int shift = 1; shift < 64; shift *= 2)
        {
            uint prior = _m.Result(Op.ShiftLeftLogical, type, prefix, I(shift));
            prefix = _m.Result(Op.BitwiseXor, type, prefix, prior);
        }

        return prefix;
    }

    private void Statement(IOperation op)
    {
        if (_terminated)
            return;
        if (ir.Plan.Manual != null && ManualStatement(op))
            return;
        switch (op)
        {
            case IBlockOperation block:
                foreach (var child in block.Operations)
                    Statement(child);
                break;
            case IVariableDeclarationGroupOperation group:
                foreach (var declaration in group.Declarations)
                {
                    foreach (var variable in declaration.Declarators)
                    {
                        uint slot = _m.Local(TypeId(variable.Symbol.Type));
                        _locals.Add(variable.Symbol, slot);
                        if (variable.Initializer != null)
                        {
                            var value = variable.Initializer.Value;
                            if (!ir.Plan.Effects.Modified.Contains(variable.Symbol.Name) && ValidIndex(value))
                                _ = _linearIndices.Add(variable.Symbol);
                            if (report != null && !ir.Plan.Effects.Modified.Contains(variable.Symbol.Name) && !MayVary(value))
                                _ = _uniformLocals.Add(variable.Symbol);
                            _m.Emit(Op.Store, slot, Value(value));
                        }
                    }
                }

                break;
            case IExpressionStatementOperation expression:
                Statement(expression.Operation);
                break;
            case ISimpleAssignmentOperation assignment:
                if (StoreBlocked(assignment) || StoreOffset(assignment) || StoreScatter(assignment))
                    break;
                uint address = Address(assignment.Target);
                uint assigned = Value(assignment.Value);
                uint logical = TypeId(assignment.Target.Type);
                uint storage = _m.StorageType(logical);
                if (storage != logical && Access(assignment.Target) != null)
                    assigned = _m.Result(Op.CopyLogical, storage, assigned);
                _m.Emit(Op.Store, address, assigned);
                break;
            case ICompoundAssignmentOperation
            {
                IsChecked: false, InConversion.IsIdentity: true,
                OutConversion.IsIdentity: true
            } compound:
                uint type = TypeId(compound.Type);
                uint target = Address(compound.Target);
                uint result = Binary(compound, compound.OperatorKind, type, type,
                    _m.Result(Op.Load, type, target), Value(compound.Value));
                _m.Emit(Op.Store, target, result);
                break;
            case ICompoundAssignmentOperation { IsChecked: false } narrow
                when narrow.Type?.SpecialType is SpecialType.System_Byte or SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_UInt16:
                uint temp = Address(narrow.Target);
                uint operand = TypeId(narrow.Type);
                uint current = ConvertValue(_m.Result(Op.Load, operand, temp), operand, _m.Int);
                uint combined = Binary(narrow, narrow.OperatorKind, _m.Int, _m.Int, current,
                    ConvertValue(Value(narrow.Value), TypeId(narrow.Value.Type), _m.Int));
                _m.Emit(Op.Store, temp, Narrow(ConvertValue(combined, _m.Int, operand), narrow.Type));
                break;
            case IIncrementOrDecrementOperation { IsChecked: false } inc when !_m.IsFloat(TypeId(inc.Type)):
                uint counter = TypeId(inc.Type);
                uint next = _m.Result(inc.Kind == OperationKind.Increment ? Op.IAdd : Op.ISub,
                    counter, Value(inc.Target), _m.Constant(counter, 1));
                _m.Emit(Op.Store, Address(inc.Target), Narrow(next, inc.Type!));
                break;
            case IConditionalOperation branch:
                WarnDivergence(branch.Condition);
                Branch(Value(branch.Condition), () => Statement(branch.WhenTrue), () =>
                {
                    if (branch.WhenFalse != null)
                        Statement(branch.WhenFalse);
                });
                break;
            case IWhileLoopOperation { ConditionIsTop: true, Condition: { } condition } loop:
                Loop(condition, loop.Body, () => { });
                break;
            case IForLoopOperation loop:
                foreach (var before in loop.Before)
                    Statement(before);
                Loop(loop.Condition, loop.Body, () =>
                {
                    foreach (var increment in loop.AtLoopBottom)
                        Statement(increment);
                });
                break;
            case IBranchOperation jump when _loops.Count > 0 && jump.BranchKind is BranchKind.Break or BranchKind.Continue:
                _m.Emit(Op.Branch, jump.BranchKind == BranchKind.Break ? _loops.Peek().Exit : _loops.Peek().Next);
                _terminated = true;
                break;
            case IBranchOperation { BranchKind: BranchKind.Continue } or IReturnOperation { ReturnedValue: null }
                when reduction == null:
                _m.Emit(Op.Return);
                _terminated = true;
                break;
            case IInvocationOperation call when call.TargetMethod.ContainingType.ToDisplayString() == "IspcSharp.Atomic":
                Atomic(call);
                break;
            case IEmptyOperation:
                break;
            default:
                throw Unsupported(op);
        }
    }

    private void Branch(uint predicate, Action yesBody, Action noBody)
    {
        uint yes = _m.Id(), no = _m.Id(), merge = _m.Id();
        _m.Emit(Op.SelectionMerge, merge, 0);
        _m.Emit(Op.BranchConditional, predicate, yes, no);
        _m.Emit(Op.Label, yes);
        yesBody();
        if (!_terminated)
            _m.Emit(Op.Branch, merge);
        _terminated = false;
        _m.Emit(Op.Label, no);
        noBody();
        if (!_terminated)
            _m.Emit(Op.Branch, merge);
        _terminated = false;
        _m.Emit(Op.Label, merge);
    }

    private uint Choose(uint type, uint predicate, Func<uint> yes, Func<uint> no)
    {
        uint slot = _m.Local(type);
        Branch(predicate, () => _m.Emit(Op.Store, slot, yes()), () => _m.Emit(Op.Store, slot, no()));
        return _m.Result(Op.Load, type, slot);
    }

    private void Loop(IOperation? condition, IOperation body, Action increment, uint cursorSlot = 0)
    {
        uint header = _m.Id(), check = _m.Id(), begin = _m.Id(), repeat = _m.Id(), end = _m.Id();
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, header);
        _m.Emit(Op.LoopMerge, end, repeat, 0);
        _m.Emit(Op.Branch, check);
        _m.Emit(Op.Label, check);
        if (condition != null)
            WarnDivergence(condition);
        uint test = condition == null ? _m.Constant(_m.Bool, 1) : Value(condition);
        if (cursorSlot != 0)
        {
            _gangBase = ReadLocal(_m.Int, cursorSlot);
            test = Less(_gangBase, _count);
        }

        _m.Emit(Op.BranchConditional, test, begin, end);
        _m.Emit(Op.Label, begin);
        _loops.Push((end, repeat));
        if (cursorSlot == 0)
            Statement(body);
        else
            ManualBody((IInvocationOperation)body);
        _ = _loops.Pop();
        if (!_terminated)
            _m.Emit(Op.Branch, repeat);
        _terminated = false;
        _m.Emit(Op.Label, repeat);
        increment();
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, end);
    }

    private bool MayVary(IOperation expression) => expression.DescendantsAndSelf().Any(o =>
        o is IArrayElementReferenceOperation ||
        (o is ILocalReferenceOperation { Local.IsConst: false } local && !_uniformLocals.Contains(local.Local)));

    private void WarnDivergence(IOperation condition)
    {
        if (report != null && MayVary(condition))
        {
            report(Diagnostic.Create(GpuRules.Divergence, condition.Syntax.GetLocation()));
        }
    }

    private uint Value(IOperation op)
    {
        uint type = TypeId(op.Type);
        if (op.ConstantValue.HasValue)
            return Literal(type, op.ConstantValue.Value);
        if (ir.Plan.Manual != null && ManualValue(op, type) is { } result)
            return result;
        if (Access(op) is { } access)
            return Read(access, type);

        switch (op)
        {
            case IParameterReferenceOperation arg when _arguments.TryGetValue(arg.Parameter, out uint argument):
                return argument;
            case IParameterReferenceOperation p when _values.TryGetValue(p.Parameter.Name, out uint parameter):
                return parameter;
            case IArrayElementReferenceOperation
            {
                ArrayReference: IFieldReferenceOperation { Instance: { } owner } member,
                Indices.Length: 1
            } item:
                return MemberElement(item, member, owner, type);
            case ILocalReferenceOperation l when !_locals.ContainsKey(l.Local) && _values.TryGetValue(l.Local.Name, out uint index):
                return index;
            case ILocalReferenceOperation:
                return _m.Result(Op.Load, type, Address(op, write: false));
            case IFieldReferenceOperation { Instance: null } reference when _staticFields.TryGetValue(reference.Field, out uint captured):
                return captured;
            case IFieldReferenceOperation { Instance: { } instance } field:
                return _m.Result(Op.CompositeExtract, type, Value(instance), FieldIndex(field));
            case IObjectCreationOperation { Arguments.Length: 0, Initializer: { } init }:
                return Construct(op, init, type);
            case IConversionOperation convert when convert.Conversion.IsIdentity:
                return Value(convert.Operand);
            case IConversionOperation { IsChecked: false } convert when GpuTypes.Scalar(convert.Operand.Type!) && GpuTypes.Scalar(op.Type!):
                return Narrow(ConvertValue(Value(convert.Operand), TypeId(convert.Operand.Type), type), op.Type!);
            case IUnaryOperation { IsChecked: false } unary:
                var code = unary.OperatorKind switch
                {
                    UnaryOperatorKind.Minus => _m.IsFloat(type) ? Op.FNegate : Op.SNegate,
                    UnaryOperatorKind.Not => Op.LogicalNot,
                    UnaryOperatorKind.BitwiseNegation => type == _m.Bool ? Op.LogicalNot : Op.Not,
                    _ => throw Unsupported(op)
                };
                return WrapLane(op.Type, _m.Result(code, type, Value(unary.Operand)));
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalAnd } and:
                return Choose(type, Value(and.LeftOperand), () => Value(and.RightOperand), () => _m.Constant(type, 0));
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalOr } or:
                return Choose(type, Value(or.LeftOperand), () => _m.Constant(type, 1), () => Value(or.RightOperand));
            case IBinaryOperation { IsChecked: false } binary:
                return Binary(op, binary.OperatorKind, TypeId(binary.LeftOperand.Type), type,
                    Value(binary.LeftOperand), Value(binary.RightOperand));
            case IConditionalOperation { WhenFalse: { } other } select:
                return Choose(type, Value(select.Condition), () => Value(select.WhenTrue), () => Value(other));
            case IInvocationOperation call:
                return Call(call, type);
            default:
                throw Unsupported(op);
        }
    }

    // GLSL.std.450 Round leaves halfway ties to the driver. Truncate first
    // so adding 0.5 cannot round the preceding representable value up.
    private uint RoundAway(uint type, uint value)
    {
        uint integral = _m.Result(Op.ExtInst, type, _m.Math, 3, value);
        uint fraction = _m.Result(Op.ExtInst, type, _m.Math, 4, _m.Result(Op.FSub, type, value, integral));
        uint half = type == _m.Float ? Literal(type, 0.5f) : Literal(type, 0.5);
        uint increment = _m.Result(Op.FOrdGreaterThanEqual, _m.Bool, fraction, half);
        uint sign = _m.Result(Op.ExtInst, type, _m.Math, 6, value);
        return Select(type, increment, _m.Result(Op.FAdd, type, integral, sign), integral);
    }

    private uint Call(IInvocationOperation call, uint type)
    {
        var method = call.TargetMethod;
        if (!method.IsStatic || method.IsGenericMethod || method.Parameters.Length != call.Arguments.Length ||
            method.Parameters.Any(p => p.RefKind != RefKind.None))
        {
            throw Unsupported(call);
        }

        if (method.Name == "Round" && method.ContainingType.ToDisplayString() is "System.MathF" or "System.Math" &&
            method.Parameters.Length == 2 && method.Parameters[1].Type.ToDisplayString() == "System.MidpointRounding")
        {
            var mode = call.Arguments.Single(a => a.Parameter!.Ordinal == 1).Value.ConstantValue;
            if (!mode.HasValue || mode.Value is not int rounding)
                throw Unsupported(call);
            uint value = Value(call.Arguments.Single(a => a.Parameter!.Ordinal == 0).Value);
            if (rounding == 1)
                return RoundAway(type, value);

            uint code = rounding switch { 0 => 2, 2 => 3, 3 => 8, 4 => 9, _ => throw Unsupported(call) };
            return _m.Result(Op.ExtInst, type, _m.Math, code, value);
        }

        // Bind by parameter ordinal so named arguments keep their C# meaning.
        uint[] args = [.. call.Arguments.OrderBy(a => a.Parameter?.Ordinal).Select(a => Value(a.Value))];
        string owner = method.ContainingType.ToDisplayString();
        if (owner == "IspcSharp.Spmd")
        {
            if (method.Name is "Coherent" or "CoherentIndex")
                return args[0];
            if (method.Name == "Unmasked")
                return _m.Constant(_m.Bool, 1);
            if (method.Name == "MultiplyHighUnsigned")
            {
                uint Widen(uint v) => _m.Result(Op.UConvert, _m.ULong, _m.Result(Op.Bitcast, _m.UInt, v));
                uint product = _m.Result(Op.IMul, _m.ULong, Widen(args[0]), Widen(args[1]));
                uint high = _m.Result(Op.ShiftRightLogical, _m.ULong, product, _m.Constant(_m.Int, 32));
                return ConvertValue(high, _m.ULong, _m.Int);
            }
        }

        if (owner == "IspcSharp.LaneBits" && method.Name == "PrefixXor")
            return PrefixXor(args[0], type);

        if (owner == "IspcSharp.LaneBits" && args.Length == 2 && (type == _m.UInt || type == _m.ULong) && method.Name is "Deposit" or "Extract")
            return PermuteBits(args[0], args[1], method.Name == "Deposit", type);

        if (owner == "IspcSharp.LaneBits" && args.Length == 1 && type == _m.Int)
        {
            if (method.Name == "PopCount")
                return _m.Result(Op.BitCount, type, args[0]);
            if (method.Name is "LeadingZeros" or "TrailingZeros")
            {
                uint bits = method.Name == "LeadingZeros" ? _m.Result(Op.BitReverse, type, args[0]) : args[0];
                return _m.Result(Op.BitCount, type, _m.Result(Op.BitwiseAnd, type, _m.Result(Op.Not, type, bits),
                    _m.Result(Op.ISub, type, bits, _m.Constant(type, 1))));
            }
        }

        if (owner is "System.MathF" or "System.Math" &&
            method.Parameters.All(p => TypeId(p.Type) == type))
        {
            if (method.Name is "Min" or "Max" && args.Length == 2)
                return _m.Combine(method.Name == "Min" ? ReduceOp.Min : ReduceOp.Max, type, args[0], args[1]);
            if (method.Name == "Clamp" && args.Length == 3)
                return _m.Combine(ReduceOp.Min, type, _m.Combine(ReduceOp.Max, type, args[0], args[1]), args[2]);
            if (method.Name == "Abs" && args.Length == 1)
                return _m.Result(Op.ExtInst, type, _m.Math, _m.IsFloat(type) ? 4u : 5u, args[0]);
            if (!_m.IsFloat(type))
                throw Unsupported(call);
            if (method.Name == "Cbrt" && args.Length == 1 && type == _m.Float)
            {
                uint magnitude = _m.Result(Op.ExtInst, type, _m.Math, 4, args[0]);
                uint root = _m.Result(Op.ExtInst, type, _m.Math, 26, magnitude, Literal(type, 1f / 3f));
                uint sign = _m.Result(Op.BitwiseAnd, _m.UInt, _m.Result(Op.Bitcast, _m.UInt, args[0]),
                    _m.Constant(_m.UInt, 0x80000000));
                return _m.Result(Op.Bitcast, type, _m.Result(Op.BitwiseOr, _m.UInt, sign, _m.Result(Op.Bitcast, _m.UInt, root)));
            }

            uint instruction = (method.Name, args.Length) switch
            {
                ("Round", 1) => 2,
                ("Truncate", 1) => 3,
                ("Floor", 1) => 8,
                ("Ceiling", 1) => 9,
                ("Sin", 1) => 13,
                ("Cos", 1) => 14,
                ("Tan", 1) => 15,
                ("Asin", 1) => 16,
                ("Acos", 1) => 17,
                ("Atan", 1) => 18,
                ("Sinh", 1) => 19,
                ("Cosh", 1) => 20,
                ("Tanh", 1) => 21,
                ("Asinh", 1) => 22,
                ("Acosh", 1) => 23,
                ("Atanh", 1) => 24,
                ("Atan2", 2) => 25,
                ("Pow", 2) => 26,
                ("Exp", 1) => 27,
                ("Log", 1) => 28,
                ("Log2", 1) => 30,
                ("Sqrt", 1) => 31,
                ("FusedMultiplyAdd", 3) => 50,
                _ => throw Unsupported(call)
            };
            if (instruction is >= 13 and <= 30 && _m.IsWide(type))
            {
                return instruction switch
                {
                    13 => Sin64(args[0]),
                    18 => Atan64(args[0]),
                    26 => Pow64(args[0], args[1]),
                    27 => Exp64(args[0]),
                    28 => Log64(args[0]),
                    30 => _m.Result(Op.FMul, type, Log64(args[0]), Literal(type, 1.4426950408889634)),
                    _ => throw Unsupported(call)
                };
            }

            return _m.Result(Op.ExtInst, type, [_m.Math, instruction, .. args]);
        }

        if (!method.GetAttributes().Any(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdFunctionAttribute")
            || method.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() is not MethodDeclarationSyntax source
            || !_active.Add(method))
        {
            throw Unsupported(call);
        }

        // Inline pure scalar helpers. The bound return operation includes implicit numeric conversions.
        var model = compilation.GetSemanticModel(source.SyntaxTree);
        if (model.GetOperation(source) is not IMethodBodyOperation body ||
            (body.ExpressionBody ?? body.BlockBody) is not { Operations.Length: > 0 } block ||
            block.Operations[block.Operations.Length - 1] is not IReturnOperation { ReturnedValue: { } expression } ||
            block.Operations.Take(block.Operations.Length - 1).Any(o => o is not IVariableDeclarationGroupOperation))
        {
            throw new GpuProblem(GpuRules.Operation, "GPU helpers require local declarations followed by a return expression.", call.Syntax.GetLocation());
        }

        for (int i = 0; i < args.Length; i++)
            _arguments.Add(method.Parameters[i], args[i]);
        // A helper may be inlined multiple times. Give each invocation its own locals.
        for (int i = 0; i < block.Operations.Length - 1; i++)
            Statement(block.Operations[i]);
        uint result = Value(expression);
        foreach (var local in block.Locals)
            _ = _locals.Remove(local);
        foreach (var parameter in method.Parameters)
            _ = _arguments.Remove(parameter);
        _ = _active.Remove(method);
        return result;
    }

    private uint Binary(IOperation op, BinaryOperatorKind kind, uint input, uint output, uint a, uint b)
    {
        bool fp = _m.IsFloat(input);
        bool unsigned = _m.IsUnsigned(input);
        bool boolean = input == _m.Bool;
        var code = kind switch
        {
            BinaryOperatorKind.Add => fp ? Op.FAdd : Op.IAdd,
            BinaryOperatorKind.Subtract => fp ? Op.FSub : Op.ISub,
            BinaryOperatorKind.Multiply => fp ? Op.FMul : Op.IMul,
            BinaryOperatorKind.Divide => fp ? Op.FDiv : unsigned ? Op.UDiv : Op.SDiv,
            BinaryOperatorKind.Remainder => fp ? Op.FRem : unsigned ? Op.UMod : Op.SRem,
            BinaryOperatorKind.LessThan => fp ? Op.FOrdLessThan : unsigned ? Op.ULessThan : Op.SLessThan,
            BinaryOperatorKind.GreaterThan => fp ? Op.FOrdGreaterThan : unsigned ? Op.UGreaterThan : Op.SGreaterThan,
            BinaryOperatorKind.LessThanOrEqual => fp ? Op.FOrdLessThanEqual : unsigned ? Op.ULessThanEqual : Op.SLessThanEqual,
            BinaryOperatorKind.GreaterThanOrEqual => fp ? Op.FOrdGreaterThanEqual : unsigned ? Op.UGreaterThanEqual : Op.SGreaterThanEqual,
            BinaryOperatorKind.Equals => fp ? Op.FOrdEqual : boolean ? Op.LogicalEqual : Op.IEqual,
            BinaryOperatorKind.NotEquals => fp ? Op.FUnordNotEqual : boolean ? Op.LogicalNotEqual : Op.INotEqual,
            BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.And => boolean ? Op.LogicalAnd : Op.BitwiseAnd,
            BinaryOperatorKind.ConditionalOr or BinaryOperatorKind.Or => boolean ? Op.LogicalOr : Op.BitwiseOr,
            BinaryOperatorKind.ExclusiveOr => boolean ? Op.LogicalNotEqual : Op.BitwiseXor,
            BinaryOperatorKind.RightShift => unsigned ? Op.ShiftRightLogical : Op.ShiftRightArithmetic,
            BinaryOperatorKind.UnsignedRightShift => Op.ShiftRightLogical,
            BinaryOperatorKind.LeftShift => Op.ShiftLeftLogical,
            _ => throw Unsupported(op)
        };
        if (code is Op.ShiftLeftLogical or Op.ShiftRightArithmetic or Op.ShiftRightLogical)
            b = _m.Result(Op.BitwiseAnd, _m.Int, b, _m.Constant(_m.Int, _m.IsWide(input) ? 63u : 31u));
        // Manual kernels keep inactive invocations alive for collectives.
        // Their masked loads produce zero, which would make a speculative
        // integer divide undefined even though its result is never stored.
        if (ir.Plan.Manual != null && code is Op.SDiv or Op.UDiv or Op.SRem or Op.UMod)
            b = Select(input, Equal(b, _m.Constant(input, 0)), _m.Constant(input, 1), b);

        // Signed OpSRem on negative operands is not portable in Vulkan.
        // Reconstruct the C# remainder with the quotient truncated toward zero.
        if (code == Op.SRem)
        {
            uint quotient = _m.Result(Op.SDiv, input, a, b);
            return _m.Result(Op.ISub, output, a, _m.Result(Op.IMul, input, quotient, b));
        }

        uint result = _m.Result(code, output, a, b);
        return GpuTypes.Half(op.Type!) ? Narrow(result, op.Type!) : WrapLane(op.Type, result);
    }
}
