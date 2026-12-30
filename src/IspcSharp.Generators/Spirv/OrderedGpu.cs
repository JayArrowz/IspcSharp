using System.Linq;
using System.Text;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Generators.Spirv;

internal static partial class GpuGenerator
{
    private static Output OrderedGpu(StringBuilder code, string hint, string access, IMethodSymbol symbol, string name,
        string parameters, OrderedRange loop, SemanticModel model)
    {
        const string Vk = "global::IspcSharp.Vulkan";
        var runtime = model.Compilation.GetTypeByMetadataName("IspcSharp.Vulkan.GpuAlgorithms");
        bool expand = loop.Expand != null;
        if (runtime?.GetMembers(expand ? "ExpandRange" : "ScanRange").Length is not > 0)
            throw new GpuProblem(GpuRules.Runtime, "Reference the matching IspcSharp.Vulkan runtime.");
        string gpu = "__device";
        while (symbol.Parameters.Any(p => p.Name == gpu || p.Name == gpu + "Result"))
            gpu += "_";
        string result = gpu + "Result";
        string args = string.Concat(symbol.Parameters.Select(p => ", @" + p.Name));
        string count = loop.Limit ? "@" + symbol.Parameters[2].Name : "@" + symbol.Parameters[0].Name + ".Length";
        string field = "__" + name + "Passes";
        _ = code.AppendLine($"    private static readonly {Vk}.GpuKernel[] {field} = [");
        int maximum = 0;
        for (int i = 0; i < (expand ? 2 : loop.Steps.Count + 1); i++)
        {
            var module = new SpirvModule(false, false, false);
            if (loop.Expand is { } exp)
                module.EmitExpansion(exp, loop.Element, i != 0);
            else
                module.EmitPlane(loop, i);
            if (!expand && i < loop.Steps.Count && loop.Steps[i].Alternating)
                maximum |= 1 << i;
            _ = code.AppendLine("        new(");
            AppendModule(code, module.Finish());
            _ = expand
                ? code.AppendLine($", {(i == 0 ? 2 : 5)}, 2, false) {{ RequiresInt64 = true, AtomicBindings = {(i == 0 ? 0 : 16)} }},")
                : code.AppendLine($", {2 + i}, 1, false),");
        }

        string invoke = expand
            ? $"ExpandRange({gpu}, {field}{args}, {result}, {loop.Expand!.Bound(loop.Element)})"
            : $"ScanRange({gpu}, {field}, {maximum}, {(loop.Stop ? "true" : "false")}, {count}, @{symbol.Parameters[0].Name}, @{symbol.Parameters[1].Name}, {result})";
        _ = code.AppendLine($$"""
                ];
                /// <summary>Run the generated passes and read the output count.</summary>
                {{access}} static int {{name}}_Gpu({{Vk}}.GpuDevice {{gpu}}{{parameters}})
                {
                    using var {{result}} = {{gpu}}.Allocate<int>(1);
                    {{name}}_Gpu({{gpu}}{{args}}, {{result}});
                    return {{result}}.Download()[0] is >= 0 and var length ? length
                        : throw new global::System.ArgumentException("Output too small.");
                }
                /// <summary>Record the ordered range with a resident output count.</summary>
                {{access}} static void {{name}}_Gpu({{Vk}}.IGpuDispatcher {{gpu}}{{parameters}}, {{Vk}}.GpuBuffer<int> {{result}})
                    => {{Vk}}.GpuAlgorithms.{{invoke}};
            }
            """);
        return new Output(hint, code.ToString());
    }
}

internal sealed partial class SpirvModule
{
    // Each pass materializes a predicate for the next scan. An alternating
    // recurrence is the parity of the distance to the last reset. An XOR
    // recurrence is the low bit of an inclusive integer sum.
    internal void EmitPlane(OrderedRange loop, int pass)
    {
        uint input = Buffer(Int, 0), output = Buffer(Int, (uint)pass + 1);
        uint[] planes = [.. Enumerable.Range(1, pass).Select(i => Buffer(Int, (uint)i))];
        uint n = PushConstants([Int])[0];
        When(Less(X, n), () =>
        {
            uint x = LoadElement(Int, input, X);
            uint Read(Plane p)
            {
                if (p is Comparison test)
                {
                    var opcode = test.Operator switch
                    {
                        "==" => Op.IEqual,
                        "!=" => Op.INotEqual,
                        "<" => Op.SLessThan,
                        ">" => Op.SGreaterThan,
                        "<=" => Op.SLessThanEqual,
                        _ => Op.SGreaterThanEqual
                    };
                    return Result(opcode, Bool, x, C(unchecked((uint)test.Constant)));
                }

                if (p is Logic logic)
                {
                    uint a = Read(logic.Left);
                    if (logic.Right == null)
                        return Result(Op.LogicalNot, Bool, a);
                    var opcode = logic.Operator switch { "&" => Op.LogicalAnd, "|" => Op.LogicalOr, _ => Op.LogicalNotEqual };
                    return Result(opcode, Bool, a, Read(logic.Right));
                }

                var state = (State)p;
                int j = 0;
                while (loop.Steps[j].Id != state.Id)
                    j++;
                uint count = state.Inclusive ? AddI(X, C(1)) : X;
                uint prefix = state.Inclusive ? LoadElement(Int, planes[j], X)
                    : GuardedLoad(Int, planes[j], SubI(X, C(1)), Less(C(0), X));
                uint bits = loop.Steps[j].Alternating ? SubI(count, prefix) : prefix;
                return Result(Op.INotEqual, Bool, Result(Op.BitwiseAnd, Int, bits, C(1)), C(0));
            }

            var scan = pass < loop.Steps.Count ? loop.Steps[pass] : null;
            uint flag = Read(scan?.Predicate ?? loop.Condition!);
            uint word = scan is { Alternating: true }
                ? Result(Op.Select, Int, flag, C(0), AddI(X, C(1)))
                : Result(Op.Select, Int, flag, C(1), C(0));
            Emit(Op.Store, Element(Int, output, X), word);
        });
    }
}
