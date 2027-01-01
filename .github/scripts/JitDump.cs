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
        if (method.Name.EndsWith("_Simd", StringComparison.Ordinal) ||
            method.Name.EndsWith("__TryRows", StringComparison.Ordinal) ||
            (method.Name.Contains("_ParallelSimd>", StringComparison.Ordinal) && !method.Name.Contains("__WideProducts", StringComparison.Ordinal)) ||
            method.Name is "TopKSimd" or "Pack64Auto" or "WidenSimd" or "NarrowSimd" or "MaskWalk" or "SimdVByte" or
                "ShiftSimd" or "LaneShiftSimd" or "RotateSimd" or "ShuffleSimd" or "SimdVShort" or "Full64Simd" or "Pack32Simd" or
                "ArgMinMaxSimd" or "Separate" or "Plain" or "Hint" or "Streaming" or "Cached" or
                "AnyGuards" or "WalkDense" or "WalkBatches" ||
            method.Name is "SparseTableLevel_ParallelSimd" or "ShortMix_ParallelSimd" ||
            (Vector512.IsHardwareAccelerated && method.Name.Contains("__WideProducts512", StringComparison.Ordinal)) ||
            (Vector256.IsHardwareAccelerated && method.Name.Contains("__WideProducts256", StringComparison.Ordinal)))
        {
            RuntimeHelpers.PrepareMethod(method.MethodHandle);
        }
    }
}

// The packed filter and selection benchmarks call non-inlined library methods.
// Resolve the copy belonging to this revision, including for the archived baseline.
var runtime = context.LoadFromAssemblyName(assembly.GetReferencedAssemblies().Single(n => n.Name == "IspcSharp"));
foreach (var (typeName, methodName) in new[]
{
    ("IspcSharp.Reduce", "TopK"),
    ("IspcSharp.Reduce", "SumBytes"),
    ("IspcSharp.Reduce", "SumBytesNarrow"),
    ("IspcSharp.Reduce", "SumBytes512"),
    ("IspcSharp.Memory", "MultiplyHigh"),
    ("IspcSharp.Memory", "Lookup"),
    ("IspcSharp.Memory", "MostlyShared"),
    ("IspcSharp.Memory+IntLookup", "IsLogTable"),
    ("IspcSharp.HalfMath", "Apply"),
    ("IspcSharp.Memory", "LookupIndependent"),
    ("IspcSharp.Memory", "PackDense"),
    ("IspcSharp.Memory", "WalkSparse"),
    ("IspcSharp.Memory", "PackedStoreActive"),
    ("IspcSharp.BitPacking", "Pack"),
    ("IspcSharp.Memory", "PackGreaterThan")
})
{
    if (runtime.GetType(typeName) is not { } type)
        continue;
    foreach (var method in type.GetMethods(Flags))
    {
        if (method.Name == methodName && !method.ContainsGenericParameters)
            RuntimeHelpers.PrepareMethod(method.MethodHandle);
    }
}

// Large disjoint streams bypass the cached loop in the generated method.
// Prepare both value-type specializations without executing either kernel.
if (runtime.GetType("IspcSharp.Memory") is { } memory &&
    memory.GetMethod("AlignedBlocks", Flags) is { IsGenericMethodDefinition: true } blocks)
{
    foreach (string operation in new[] { "Sum", "ScaledSum" })
    {
        if (memory.GetNestedType(operation, BindingFlags.NonPublic) is { } op)
            RuntimeHelpers.PrepareMethod(blocks.MakeGenericMethod(op).MethodHandle);
    }
}
