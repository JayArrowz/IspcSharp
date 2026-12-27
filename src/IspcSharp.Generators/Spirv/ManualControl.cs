using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    private readonly Stack<(uint Active, uint Exited, uint Returned)> _states = [];
    private uint State(string name, IOperation op)
    {
        if (_states.Count == 0)
            throw Unsupported(op);
        var (stateActive, stateExited, stateReturned) = _states.Peek();
        return name switch
        {
            "Active" => stateActive,
            "Exited" => stateExited,
            "Returned" => stateReturned,
            _ => throw Unsupported(op)
        };
    }

    private bool ManualStatement(IOperation op)
    {
        switch (op)
        {
            case IReturnOperation { IsImplicit: true, ReturnedValue: null }:
                return true;
            case IDeconstructionAssignmentOperation { Target: IDeclarationExpressionOperation { Expression: ITupleOperation tuple } } split:
                uint value = Value(split.Value);
                for (int i = 0; i < tuple.Elements.Length; i++)
                {
                    if (tuple.Elements[i] is not ILocalReferenceOperation local)
                        throw Unsupported(split);
                    uint type = TypeId(local.Type);
                    _locals.Add(local.Local, NewLocal(type, _m.Result(Op.CompositeExtract, type, value, (uint)i)));
                }

                return true;
            case IForEachLoopOperation loop:
                Enumerate(loop);
                return true;
            case ISimpleAssignmentOperation { Target: IArrayElementReferenceOperation } assignment:
                GangResult(assignment);
                return true;
            case ISimpleAssignmentOperation { Target: IDiscardOperation } discard:
                Statement(discard.Value);
                return true;
            case IInvocationOperation call when call.TargetMethod.ContainingNamespace.ToDisplayString() == "IspcSharp":
                var args = Args(call);
                switch (call.TargetMethod.ContainingType.Name)
                {
                    case "Spmd" when call.TargetMethod.Name == "If":
                        uint active = Value(args[0]), condition = Value(args[1]);
                        void Run(IOperation branch, uint mask)
                        {
                            var f = Lambda(branch);
                            _arguments.Add(f.Symbol.Parameters[0], mask);
                            Branch(Any(mask), () => Statement(f.Body), () => { });
                            _ = _arguments.Remove(f.Symbol.Parameters[0]);
                        }

                        Run(args[2], And(active, condition));
                        if (!args[3].ConstantValue.HasValue)
                            Run(args[3], And(active, Not(condition)));
                        break;
                    case "Spmd" when call.TargetMethod.Name == "While":
                        ManualWhile(args);
                        break;
                    case "LoopState":
                        if (_states.Count == 0)
                            throw Unsupported(call);
                        var (stateActive, stateExited, stateReturned) = _states.Peek();
                        uint current = ReadLocal(_m.Bool, stateActive), lanes = And(current, Value(args[0]));
                        _m.Emit(Op.Store, stateActive, And(current, Not(lanes)));
                        if (call.TargetMethod.Name != "Continue")
                            _m.Emit(Op.Store, stateExited, Or(ReadLocal(_m.Bool, stateExited), lanes));
                        if (call.TargetMethod.Name == "Return")
                            _m.Emit(Op.Store, stateReturned, Or(ReadLocal(_m.Bool, stateReturned), lanes));
                        break;
                    case "UnsignedLanes":
                        _ = Unsigned(call, args, 0);
                        break;
                    case "Atomic":
                        _ = ManualAtomic(call, returnValue: false);
                        break;
                    default:
                        if (call.TargetMethod.ContainingType.Name is not ("HalfIO" or "Memory") &&
                            LaneType(call.TargetMethod.ContainingType) == null)
                        {
                            throw Unsupported(call);
                        }

                        _ = ManualMemory(call, args);
                        break;
                }

                return true;
            default:
                return false;
        }
    }

    private uint Any(uint mask) => Not(Equal(Ballot(mask, _gangWidth), I(0)));

    private void ManualWhile(IOperation[] args)
    {
        var condition = Lambda(args[1]);
        var body = Lambda(args[2]);
        if (condition.Body.Operations.Length != 1 || condition.Body.Operations[0] is not IReturnOperation { ReturnedValue: { } predicate })
            throw Unsupported(condition);
        uint active = NewLocal(_m.Bool, Value(args[0]));
        uint exited = NewLocal(_m.Bool, _m.Constant(_m.Bool, 0));
        uint returned = NewLocal(_m.Bool, _m.Constant(_m.Bool, 0));
        _states.Push((active, exited, returned));
        uint limit = Value(args[3]), iterations = NewLocal(_m.Int, I(0)), want = 0;
        Repeat(() =>
        {
            uint running = ReadLocal(_m.Bool, active);
            _arguments.Add(condition.Symbol.Parameters[0], running);
            want = And(running, Value(predicate));
            _ = _arguments.Remove(condition.Symbol.Parameters[0]);
            return And(Any(want), Less(ReadLocal(_m.Int, iterations), limit));
        }, () =>
        {
            _m.Emit(Op.Store, active, want);
            Statement(body.Body);
            _m.Emit(Op.Store, active, And(want, Not(ReadLocal(_m.Bool, exited))));
            _m.Emit(Op.Store, iterations, Add(ReadLocal(_m.Int, iterations), I(1)));
        });
        _ = _states.Pop();
    }

    private void Enumerate(IForEachLoopOperation loop)
    {
        var collection = loop.Collection;
        while (collection is IConversionOperation conversion)
            collection = conversion.Operand;
        bool unique;
        IOperation[] args;
        uint width, mask;
        if (collection is IObjectCreationOperation make && make.Type?.ToDisplayString() is "IspcSharp.ActiveLanes" or "IspcSharp.UniqueKeys")
        {
            unique = make.Type.Name == "UniqueKeys";
            args = [.. make.Arguments.OrderBy(a => a.Parameter!.Ordinal).Select(a => a.Value)];
            width = unique ? _gangWidth : I(64);
            mask = unique ? Value(args[1]) : Not(Equal(_m.Result(Op.BitwiseAnd, _m.ULong,
                _m.Result(Op.ShiftRightLogical, _m.ULong, Value(args[0]), _m.Result(Op.BitwiseAnd, _m.Int, _lane, I(63))),
                _m.Constant(_m.ULong, 1)), _m.Constant(_m.ULong, 0)));
        }
        else if (collection is not IInvocationOperation call || call.TargetMethod.ContainingType.ToDisplayString() != "IspcSharp.Spmd" ||
            call.TargetMethod.Name is not ("ForeachUnique" or "ForeachActive"))
        {
            throw Unsupported(loop);
        }
        else
        {
            unique = call.TargetMethod.Name == "ForeachUnique";
            args = Args(call);
            width = unique ? _gangWidth : Width(args[0].Type);
            mask = unique && args.Length == 1 ? _m.Constant(_m.Bool, 1) : Value(args[args.Length - 1]);
        }

        if (loop.Locals.Length != (unique ? 2 : 1))
            throw Unsupported(loop);
        uint keys = unique ? Value(args[0]) : 0;
        uint left = NewLocal(_m.Bool, mask);
        foreach (var local in loop.Locals)
            _locals.Add(local, _m.Local(TypeId(local.Type)));
        uint first = 0;
        Repeat(() =>
        {
            uint candidate = Select(_m.Int, ReadLocal(_m.Bool, left), _lane, width);
            first = Fold(_m.Int, candidate, width, width, (x, y) => _m.Combine(ReduceOp.Min, _m.Int, x, y));
            return Less(first, width);
        }, () =>
        {
            uint key = unique ? Shuffle(_m.Int, keys, first, _gangWidth) : first;
            uint group = And(ReadLocal(_m.Bool, left), Equal(unique ? keys : _lane, key));
            _m.Emit(Op.Store, _locals[loop.Locals[0]], key);
            if (unique)
                _m.Emit(Op.Store, _locals[loop.Locals[1]], group);
            Statement(loop.Body);
            _m.Emit(Op.Store, left, And(ReadLocal(_m.Bool, left), Not(group)));
        });
    }

    // Scalar results of a gang are written by its first lane only.
    private void GangResult(ISimpleAssignmentOperation assignment)
    {
        if (ir.Is2D || assignment.Target is not IArrayElementReferenceOperation
            { ArrayReference: IParameterReferenceOperation p, Indices.Length: 1 } target || target.Indices[0] is not IBinaryOperation
            { OperatorKind: BinaryOperatorKind.Divide, RightOperand: IPropertyReferenceOperation width } quotient ||
            !BaseOffset(quotient.LeftOperand) || width.Property.Name != "LaneCount" ||
            width.Property.ContainingType.ToDisplayString() is not ("IspcSharp.Spmd" or "IspcSharp.VInt" or "IspcSharp.VFloat"))
        {
            throw new GpuProblem(GpuRules.Race, "Write scalar gang results at ctx.Base / Spmd.LaneCount.", assignment.Syntax.GetLocation());
        }

        var (buffer, bit) = _bindings[p.Parameter.Name];
        if (((Writes | Linear | Gathers) & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Use a dedicated gang result buffer.");
        Writes |= bit;
        Atomics |= bit;
        uint result = Value(assignment.Value), index = Value(quotient);
        Branch(And(And(_live, Equal(_lane, I(0))), InRange(buffer, index)),
            () => _m.Emit(Op.Store, _m.Element(TypeId(assignment.Target.Type), buffer, index), result), () => { });
    }
}
