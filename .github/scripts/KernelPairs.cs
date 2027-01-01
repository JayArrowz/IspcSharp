#:property TargetFramework=net10.0
#:property PublishAot=false
#:property GenerateDocumentationFile=true

using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;

// Diagnostic only. Compare the actual two DLLs back to back on the same
// buffers without changing either BenchmarkDotNet fixture or its results.
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var baseline = Load(args[0]);
var candidate = Load(args[1]);
using var csv = File.CreateText(args[2]);
csv.WriteLine("case,data_mod4096,counts_mod4096,output_mod4096,pair,first,calls,baseline_ns,candidate_ns");

const BindingFlags Fields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
var oldLane = Fixture(baseline, "LaneFeatureBench");
var newLane = Fixture(candidate, "LaneFeatureBench");
const int N = 4096;
foreach (int padding in new[] { 0, 1, 2, 3, 4, 8, 16, 32, 128, 256 })
{
    // Vary relative page offsets while holding the number of processed
    // elements fixed. Record actual offsets since allocations can have gaps.
    var data = GC.AllocateArray<long>(N + padding, pinned: true);
    var counts = GC.AllocateArray<long>(N + padding, pinned: true);
    var output = GC.AllocateArray<long>(N, pinned: true);
    // Consume the same random sequence as LaneFeatureBench.Setup,
    // including the score and bit width between successive lanes.
    var rng = new Random(731);
    for (int i = 0; i < N; i++)
    {
        data[i] = rng.NextInt64() ^ ((long)(i & 1) << 63);
        counts[i] = rng.Next(-64, 128);
        _ = rng.Next(-32768, 32768);
        _ = rng.Next(1, 65);
    }

    foreach (var fixture in new[] { oldLane, newLane })
    {
        Set(fixture, "_data", data);
        Set(fixture, "_counts", counts);
        Set(fixture, "_output", output);
    }

    foreach (string name in new[] { "Shift", "Shuffle", "Rotate", "LaneShift" })
    {
        var previous = Bind(oldLane, name + "Simd");
        var current = Bind(newLane, name + "Simd");
        Bind(oldLane, name + "Scalar")();
        long[] expected = [.. output];
        foreach (var action in new[] { previous, current })
        {
            Array.Clear(output);
            action();
            if (!output.AsSpan().SequenceEqual(expected))
                throw new InvalidOperationException($"Invalid {name} result");
        }

        Compare($"{name}Simd,{Offset(data)},{Offset(counts)},{Offset(output)}", previous, current, 1024);
    }
}

// These large working sets are sensitive to host load. Share the initialized
// arrays across revisions and alternate the order to expose time drift.
CompareFixture("ByteSaturateAddBench", "SimdVByte", 256, ("N", 1 << 16));
CompareFixture("ByteSaturateAddBench", "GeneratedSimd", 8, ("N", 1 << 22));
CompareFixture("ByteSumBench", "SimdVByte", 16, ("N", 1 << 22));
CompareFixture("ByteSumBench", "GeneratedSimd", 16, ("N", 1 << 22));
CompareFixture("ShortFixedPointBench", "GeneratedSimd", 128, ("N", 1 << 16));
CompareFixture("ShortFixedPointBench", "GeneratedParallelSimd", 64, ("N", 1 << 16));
CompareFixture("ShortFixedPointBench", "GeneratedSimd", 4, ("N", 1 << 22));
CompareFixture("ShortFixedPointBench", "SimdVShort", 4, ("N", 1 << 22));
CompareFixture("ShortSaturateMixBench", "SimdVShort", 4, ("N", 1 << 22));
CompareFixture("ShortSaturateMixBench", "GeneratedParallelSimd", 16, ("N", 1 << 22));
CompareFixture("ClampScaleBench", "GeneratedSimd", 512, ("N", 1 << 16));
CompareFixture("ClampScaleBench", "GeneratedParallelSimd", 128, ("N", 1 << 16));
CompareFixture("ClampScaleBench", "GeneratedSimd", 4, ("N", 1 << 22));
CompareFixture("PackedFilterBench", "Packed", 16, ("MatchPercent", 99));
CompareFixture("BurstPackedFilterBench", "DenseLast", 16);
CompareFixture("GeneratedReductionBench", "GeneratedSimd", 32, ("N", 1 << 20));
CompareFixture("RmqBuildBench", "GeneratedSimd", 256, ("N", 1 << 12));
CompareFixture("RmqBuildBench", "GeneratedSimd", 8, ("N", 1 << 16));
CompareFixture("RmqBuildBench", "GeneratedSimd", 1, ("N", 1 << 20));
CompareFixture("RmqBuildBench", "GeneratedSimd", 1, ("N", 1 << 22));
CompareFixture("SaxpyBench", "GeneratedSimd", 1, ("N", 1 << 24));
CompareFixture("SaxpyBench", "GeneratedParallelSimd", 1, ("N", 1 << 24));
CompareFixture("FftBench", "GeneratedSimd", 4, ("N", 1 << 16));
CompareFixture("IntMixBench", "GeneratedParallelSimd", 4, ("N", 1 << 22));
CompareFixture("VectorAddBench", "GeneratedParallelSimd", 1, ("N", 1 << 24));
CompareFixture("FloatStreamsBench", "GeneratedSimd", 256, ("N", 1 << 16), ("Scale", false));
CompareFixture("FloatStreamsBench", "GeneratedSimd", 256, ("N", 1 << 16), ("Scale", true));
CompareFixture("DoubleTonemapBench", "GeneratedSimd", 4, ("N", 1 << 20));
CompareFixture("DoubleTonemapBench", "GeneratedParallelSimd", 6, ("N", 1 << 20));
CompareFixture("SpatialWorkBench", "Rows", 2, ("Pattern", "Stripes"));
CompareFixture("SpatialWorkBench", "Compact", 2, ("Pattern", "Stripes"));
CompareFixture("CoherentBranchBench", "AnyGuards", 8, ("Grouped", true));
foreach (int percent in new[] { 0, 10, 25, 50, 75, 90, 100 })
{
    CompareFixture("CoherentLookupBench", "Gather", 8, ("SharedPercent", percent));
    CompareFixture("CoherentLookupBench", "Coherent", 8, ("SharedPercent", percent));
}

CompareFixture("PairedTrigBench", "Separate", 2);

void CompareFixture(string type, string method, int calls, params (string Name, object Value)[] parameters)
{
    var previous = Fixture(baseline, type);
    var current = Fixture(candidate, type);
    foreach (var (name, value) in parameters)
        Set(previous, name, value);
    Bind(previous, "Setup")();
    foreach (var field in previous.GetType().GetFields(Fields))
        Set(current, field.Name, field.GetValue(previous)!);
    string argsText = string.Concat(parameters.Select(p => $" {p.Name}={p.Value}"));
    // SAXPY reads its destination. Restore the shared array outside
    // the timer so both revisions get exactly the same starting values.
    Action? reset = null;
    if (type == "SaxpyBench")
    {
        var y = (float[])previous.GetType().GetField("_y", Fields)!.GetValue(previous)!;
        float[] initial = (float[])y.Clone();
        reset = () => initial.CopyTo(y, 0);
    }

    Compare($"{type}.{method}{argsText},,,", Bind(previous, method), Bind(current, method), calls, reset);
}

void Compare(string key, Action previous, Action current, int calls, Action? reset = null)
{
    reset?.Invoke();
    previous();
    reset?.Invoke();
    current();
    for (int pair = 0; pair < 8; pair++)
    {
        bool reverse = pair % 2 != 0;
        reset?.Invoke();
        double first = Measure(reverse ? current : previous, calls);
        reset?.Invoke();
        double second = Measure(reverse ? previous : current, calls);
        csv.WriteLine($"{key},{pair},{(reverse ? "candidate" : "baseline")},{calls},{(reverse ? second : first):F2},{(reverse ? first : second):F2}");
    }
}

static double Measure(Action action, int calls)
{
    long start = Stopwatch.GetTimestamp();
    for (int i = 0; i < calls; i++)
        action();
    return Stopwatch.GetElapsedTime(start).TotalNanoseconds / calls;
}

static long Offset(long[] pinned) => Marshal.UnsafeAddrOfPinnedArrayElement(pinned, 0).ToInt64() & 4095;

static object Fixture(Assembly assembly, string name)
    => Activator.CreateInstance(assembly.GetType("IspcSharp.Benchmarks." + name, throwOnError: true)!)!;

static void Set(object fixture, string field, object value)
{
    if (fixture.GetType().GetField(field, Fields) is { } info)
        info.SetValue(fixture, value);
    else
        fixture.GetType().GetProperty(field, Fields)!.SetValue(fixture, value);
}

static Action Bind(object fixture, string name)
{
    var method = fixture.GetType().GetMethod(name)!;
    if (method.ReturnType == typeof(int))
    {
        var call = method.CreateDelegate<Func<int>>(fixture);
        return () => call();
    }

    if (method.ReturnType == typeof(long))
    {
        var call = method.CreateDelegate<Func<long>>(fixture);
        return () => call();
    }

    return method.CreateDelegate<Action>(fixture);
}

static Assembly Load(string file)
{
    string path = Path.GetFullPath(file);
    var resolver = new AssemblyDependencyResolver(path);
    var context = new AssemblyLoadContext(path);
    context.Resolving += (loader, name) => resolver.ResolveAssemblyToPath(name) is { } dependency
        ? loader.LoadFromAssemblyPath(dependency) : null;
    return context.LoadFromAssemblyPath(path);
}
