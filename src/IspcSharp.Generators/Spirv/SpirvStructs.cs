using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    private uint Construct(IOperation op, IObjectOrCollectionInitializerOperation initializer, uint type)
    {
        uint[] fields = [.. GpuTypes.Components(op.Type!, "").Select(f => _m.Constant(TypeId(f.Type), 0))];
        foreach (var member in initializer.Initializers)
        {
            if (member is not ISimpleAssignmentOperation { Target: IFieldReferenceOperation target } assignment)
                throw Unsupported(member);
            uint first = FieldIndex(target);
            if (target.Type is not IArrayTypeSymbol)
            {
                fields[first] = Value(assignment.Value);
                continue;
            }

            if (assignment.Value is not IArrayCreationOperation { DimensionSizes.Length: 1 } array ||
                array.DimensionSizes[0].ConstantValue is not { HasValue: true, Value: int size } ||
                size != GpuTypes.Length(target.Field))
            {
                throw Unsupported(member);
            }

            if (array.Initializer != null)
            {
                foreach (var element in array.Initializer.ElementValues)
                    fields[first++] = Value(element);
            }
        }

        return _m.Result(Op.CompositeConstruct, type, fields);
    }

    private uint MemberElement(IArrayElementReferenceOperation item, IFieldReferenceOperation member, IOperation owner, uint type)
    {
        int length = GpuTypes.Length(member.Field);
        if (length == 0 || item.Indices[0].Type?.SpecialType != SpecialType.System_Int32)
            throw Unsupported(item);
        uint value = Value(owner), start = FieldIndex(member);
        uint Get(int index) => _m.Result(Op.CompositeExtract, type, value, start + (uint)index);
        if (item.Indices[0].ConstantValue is { HasValue: true, Value: int literal })
            return literal >= 0 && literal < length ? Get(literal) : throw Unsupported(item);

        // Select in registers. Out-of-range dynamic indices return zero, as for buffer gathers.
        uint selector = Value(item.Indices[0]), selected = _m.Constant(type, 0);
        for (int i = 0; i < length; i++)
        {
            uint match = _m.Result(Op.IEqual, _m.Bool, selector, _m.Constant(_m.Int, (uint)i));
            selected = _m.Result(Op.Select, type, match, Get(i), selected);
        }

        return selected;
    }
}
