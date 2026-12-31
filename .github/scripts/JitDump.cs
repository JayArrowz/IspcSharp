#:property TargetFramework=net10.0
#:property PublishAot=false
#:property GenerateDocumentationFile=true

using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Loader;

// Compile the actual kernels from one revision in a fresh process. Never invoke
// the methods or mix disassembly and BenchmarkDotNet timing processes.
var path = Path.GetFullPath(args.Single());
var resolver = new AssemblyDependencyResolver(path);
var context = AssemblyLoadContext.Default;
context.Resolving += (loader, name) => resolver.ResolveAssemblyToPath(name) is { } dependency
    ? loader.LoadFromAssemblyPath(dependency) : null;
var assembly = context.LoadFromAssemblyPath(path);

const BindingFlags Flags = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public |
    BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
foreach (var type in assembly.GetTypes())
{
    if (type.ContainsGenericParameters)
        continue;
    foreach (var method in type.GetMethods(Flags))
    {
        if (method.IsAbstract || method.ContainsGenericParameters)
            continue;
        if (method.Name is "IntMix_Simd" or "DoubleTonemap_Simd" or "MultiplyAdd_Simd" or "VectorAdd_Simd" or
            "RmqQueryBatch_Simd" or "SparseTableLevel_Simd" or "GatherRead_Simd" or "SinCos_Simd" or
            "LaneShiftSimd" or "RotateSimd" or "VariableShift_Simd" or "ShuffleSimd" or "ShortQ16_Simd" or
            "ByteBrighten_Simd" or "Unsigned_Simd" or "Mix_Simd" or "ClampScale_Simd" or "Filter_Simd" ||
            (Vector512.IsHardwareAccelerated && method.Name.Contains("__WideProducts512", StringComparison.Ordinal)) ||
            (Vector256.IsHardwareAccelerated && method.Name.Contains("__WideProducts256", StringComparison.Ordinal)) ||
            method.Name.StartsWith("<IntMix_ParallelSimd>", StringComparison.Ordinal))
        {
            RuntimeHelpers.PrepareMethod(method.MethodHandle);
        }
    }
}
