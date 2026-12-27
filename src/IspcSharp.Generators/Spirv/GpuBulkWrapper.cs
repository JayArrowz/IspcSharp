using System.Linq;
using System.Text;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal static partial class GpuGenerator
{
    // Direct whole-buffer APIs keep the user's method signature on the CPU.
    // GPU outputs and ref accumulators are resident buffers owned by the caller.
    private static Output BulkWrapper(StringBuilder code, string hint, string access, IMethodSymbol method,
        IInvocationOperation call, SemanticModel model, string operation, string device, string parameters)
    {
        const string Vk = "global::IspcSharp.Vulkan";
        if (model.Compilation.GetTypeByMetadataName("IspcSharp.Vulkan.GpuAlgorithms")?.GetMembers(operation).Length is not > 0)
            throw new GpuProblem(GpuRules.Runtime, "Reference the matching IspcSharp.Vulkan runtime.");
        if (!SymbolEqualityComparer.Default.Equals(call.Type, method.ReturnType))
            throw new GpuProblem(GpuRules.Shape, "Return the bulk operation result directly.");

        string args = "";
        foreach (var arg in call.Arguments.OrderBy(a => a.Parameter!.Ordinal))
        {
            if (ManualPlan.Buffer(arg.Value) is { } p && SymbolEqualityComparer.Default.Equals(p.ContainingSymbol, method))
            {
                if (arg.Parameter!.Type.TypeKind == TypeKind.Enum)
                    args += ", (int)@" + p.Name;
                else
                    args += ", @" + p.Name;
            }
            else if (arg.Value.ConstantValue is { HasValue: true, Value: int i })
            {
                args += ", " + i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }
            else if (arg.Value.ConstantValue is { HasValue: true, Value: bool b })
            {
                args += b ? ", true" : ", false";
            }
            else
            {
                throw new GpuProblem(GpuRules.Shape, "Forward buffer and scalar parameters directly to the bulk operation.");
            }
        }

        if (method.Parameters.Any(p => p.RefKind != RefKind.None))
        {
            if (operation != "Extremum" || method.Parameters.Any(p => p.RefKind != RefKind.None &&
                (p.RefKind != RefKind.Ref || p.Type.SpecialType != SpecialType.System_Single)))
            {
                throw new GpuProblem(GpuRules.Parameter, "Only the extremum accumulator may be passed by reference.");
            }

            parameters = string.Concat(method.Parameters.Select(p =>
            {
                var element = p.RefKind == RefKind.Ref ? p.Type : KernelParameter.BufferElement(p.Type);
                string type = element == null ? GpuTypes.Name(p.Type) : $"{Vk}.GpuBuffer<{GpuTypes.Name(element)}>";
                return $", {type} @{p.Name}";
            }));
        }

        string extra = device + "Output";
        while (method.Parameters.Any(p => p.Name == extra || p.Name == extra + "Rows" || p.Name == extra + "Columns" || p.Name == extra + "Next"))
            extra += "_";
        string returns = method.ReturnsVoid ? "void" : "int";
        string signature = $"{access} static";
        string name = method.Name + "_Gpu";
        string target = $"{Vk}.GpuAlgorithms.{operation}({device}{args}";
        if (operation == "Transpose")
        {
            if (call.TargetMethod.Name == "Transposed")
            {
                parameters += $", {Vk}.GpuBuffer<float> {extra}";
                target += ", " + extra;
            }

            parameters += $", int {extra}Rows, int {extra}Columns";
            target += $", {extra}Rows, {extra}Columns";
            returns = "void";
        }
        else if (operation is "SumBytes" or "PackGreaterThan")
        {
            bool sum = operation == "SumBytes";
            string element = sum ? "long" : "int";
            string host = sum ? "long" : "(int Next, int Written)";
            string prefix = sum ? "" : $"int {extra}Next = ";
            string result = sum ? $"{extra}.Download()[0]" : $"({extra}Next, {extra}.Download()[0])";
            _ = code.AppendLine("    /// <summary>Run and download the scalar result.</summary>")
                .AppendLine($"    {signature} {host} {name}({Vk}.GpuDevice {device}{parameters})")
                .AppendLine("    {")
                .AppendLine($"        using var {extra} = {device}.Allocate<{element}>(1);")
                .AppendLine($"        {prefix}{target}, {extra});")
                .AppendLine($"        return {result};")
                .AppendLine("    }");
            parameters += $", {Vk}.GpuBuffer<{element}> {extra}";
            target += ", " + extra;
            returns = sum ? "void" : "int";
        }

        _ = code.AppendLine("    /// <summary>Run a resident operation or enqueue it on a command list.</summary>")
            .AppendLine($"    {signature} {returns} {name}({Vk}.IGpuDispatcher {device}{parameters})")
            .AppendLine($"        => {target});")
            .AppendLine("}");
        return new Output(hint, code.ToString());
    }
}
