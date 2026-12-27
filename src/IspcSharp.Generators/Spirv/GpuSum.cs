using System;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed record Accumulator(ILocalSymbol Symbol, ReduceOp Op, IOperation Seed, int Slot);

/// <summary>Each result slot is written by one leader. Additional passes read typed partials.</summary>
internal sealed record GpuSum(Accumulator[] Terms, int Input, int Output, int Count, IOperation? Final)
{
    public bool Returns => Final != null;
    public bool Composite => Final is IObjectCreationOperation;
    public const int LaneBits = 7;
    public const uint Lanes = 1u << LaneBits;
    public const uint ElementsPerGroup = Lanes * 16;
    public bool Wide => GpuTypes.Wide(Terms[0].Symbol.Type);
    public bool Subgroups => Terms.Length == 1 && Terms[0].Op == ReduceOp.Add &&
        Terms[0].Symbol.Type.SpecialType == SpecialType.System_Single;

    public static GpuSum Match(KernelIr ir, SemanticModel model, IOperation[] statements, IParameterSymbol[] buffers,
        int count, IMethodSymbol method)
    {
        var invalid = new GpuProblem(GpuRules.Shape, "Use independent sum, min or max accumulators and finish with a result store or scalar return.");
        var final = !method.ReturnsVoid && ir.Epilogue.Count == 1 &&
            model.GetOperation(ir.Epilogue[0]) is IReturnOperation ret ? ret.ReturnedValue : null;
        if (ir.Prologue.Count == 0 || (final == null && ir.Prologue.Count != ir.Epilogue.Count))
            throw invalid;
        var variables = ir.Prologue.Select(s => model.GetOperation(s) is IVariableDeclarationGroupOperation
        { Declarations.Length: 1 } g && g.Declarations[0].Declarators.Length == 1
            ? g.Declarations[0].Declarators[0] : throw invalid).ToArray();
        var ops = ir.Plan.Reductions;
        if (ops.Count != variables.Length)
            throw invalid;

        if (final != null)
        {
            // The epilogue runs on the final leader. No lane-dependent loads
            // or side effects can be replayed there.
            if (final.DescendantsAndSelf().Any(o => o is IArrayElementReferenceOperation or IInvocationOperation
                    or IIncrementOrDecrementOperation or IPropertyReferenceOperation ||
                    (o is IAssignmentOperation && o.Parent is not IObjectOrCollectionInitializerOperation)))
            {
                throw invalid;
            }

            if (final is IObjectCreationOperation)
            {
                if (GpuTypes.Fields(method.ReturnType).Length == 0 ||
                    variables.Any(v => !SymbolEqualityComparer.Default.Equals(v.Symbol.Type, variables[0].Symbol.Type)))
                {
                    throw invalid;
                }
            }
            else if (variables.Length != 1 || !SymbolEqualityComparer.Default.Equals(variables[0].Symbol.Type, method.ReturnType))
            {
                throw invalid;
            }
        }

        int output = -1;
        var terms = new Accumulator[ops.Count];
        for (int i = 0; i < terms.Length; i++)
        {
            var variable = variables[i];
            var scalar = variable.Symbol.Type;
            if (scalar.SpecialType is not (SpecialType.System_Int32 or SpecialType.System_Single or
                SpecialType.System_Int64 or SpecialType.System_Double or SpecialType.System_UInt32 or SpecialType.System_UInt64) ||
                variable.Initializer?.Value is not { } init ||
                (!init.ConstantValue.HasValue && init is not IParameterReferenceOperation))
            {
                throw invalid;
            }

            int slot = 0;
            int binding;
            if (final != null)
            {
                binding = buffers.Length;
            }
            else if (method.ReturnsVoid && model.GetOperation(ir.Epilogue[i]) is IExpressionStatementOperation
            {
                Operation: ISimpleAssignmentOperation
                {
                    Target: IArrayElementReferenceOperation { ArrayReference: IParameterReferenceOperation dest, Indices.Length: 1 } target,
                    Value: ILocalReferenceOperation local
                }
            } && target.Indices[0].ConstantValue is { HasValue: true, Value: int index } && index == i &&
                SymbolEqualityComparer.Default.Equals(local.Local, variable.Symbol))
            {
                slot = index;
                binding = Array.FindIndex(buffers, b => SymbolEqualityComparer.Default.Equals(b, dest.Parameter));
                if (binding < 0 || statements.SelectMany(s => s.DescendantsAndSelf()).OfType<IParameterReferenceOperation>()
                    .Any(p => SymbolEqualityComparer.Default.Equals(p.Parameter, dest.Parameter)))
                {
                    throw invalid;
                }
            }
            else
            {
                throw invalid;
            }

            if (output >= 0 && output != binding)
                throw invalid;
            output = binding;
            terms[i] = new(variable.Symbol, ops[i].Op, init, slot);
        }

        int input = Array.FindIndex(buffers, b => SymbolEqualityComparer.Default.Equals(KernelParameter.BufferElement(b.Type), terms[0].Symbol.Type)
            && (output == buffers.Length || !SymbolEqualityComparer.Default.Equals(b, buffers[output])));
        return new(terms, input, output, count, final);
    }
}
