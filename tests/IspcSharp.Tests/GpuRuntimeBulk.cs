using System;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Tests;

internal sealed partial class RuntimeExample
{
    private string? _bulk;
    private string _exercise = "";
    public bool IsBulk => _bulk != null;

    public string Exercise(int index) => _exercise.Replace("JOB", "Run" + index, StringComparison.Ordinal)
        .Replace("HOST", "P" + index, StringComparison.Ordinal).Replace("WIDE", "W" + index, StringComparison.Ordinal);

    // Whole-buffer entry points forward to specialized algorithms. They have
    // no parallel driver. Run independent SIMD jobs with private destinations
    // and check both GPU wrappers, including scalar results and output sizes.
    private void Bulk(string signature, string setup, string result, string cpu, string device)
    {
        _bulk = signature;
        _exercise = $$"""
            public static void JOB(GpuDevice gpu)
            {
                {{setup}}
                {{result}}[] Cpu() { {{cpu}} }
                var expected = Cpu();
                void Check({{result}}[] actual, string mode)
                {
                    if (!expected.SequenceEqual(actual))
                    {
                        int i = 0;
                        while (i < Math.Min(expected.Length, actual.Length) && expected[i].Equals(actual[i])) i++;
                        throw new InvalidOperationException($"{mode} differs at element {i} (lengths {expected.Length} and {actual.Length})");
                    }
                }
                Spmd.ParallelForeach(2 * Spmd.LaneCount, (in c) => Check(Cpu(), "Parallel SIMD"), 1);
                {{result}}[] DefaultWidth() { {{device.Replace("KERNEL", "HOST", StringComparison.Ordinal)}} }
                {{result}}[] WideWidth() { {{device.Replace("KERNEL", "WIDE", StringComparison.Ordinal)}} }
                Check(DefaultWidth(), "GPU");
                Check(WideWidth(), "GPU32");
            }

            """;
    }

    private bool PrepareBulk()
    {
        string element = member is IMethodSymbol m ? m.Parameters[0].Type switch
        {
            IArrayTypeSymbol array => array.ElementType.ToDisplayString(),
            INamedTypeSymbol span => span.TypeArguments[0].ToDisplayString(),
            _ => throw new ArgumentException(Id)
        } : "uint";
        const string pair = "using var a = gpu.Upload(x); using var b = gpu.Upload(y); ";
        const string floats = "const int n = 32768; var x = Enumerable.Range(0, n).Select(i => (float)((i * 13) % 103 - 51)).ToArray(); ";
        switch (Owner, Name)
        {
            case ("ByteStreams", _):
                bool quoted = Name == "FilterQuoted";
                Bulk($"int K({element}[] x, byte[] y) => ByteStreams.{Name}(x, y, {(quoted ? "34, 92, 32, 9, 10, 13" : "32, 34, 92")})",
                    $"{element}[] x = [64, 32, 34, 32, 92, 34, 32, 34, 32, 9, 10, 13, 65];",
                    "int", "var y = new byte[x.Length]; return [HOST_Simd(x,y), .. y.Select(v => (int)v)];",
                    "using var a = gpu.Upload(x); using var b = gpu.Upload(new byte[x.Length]); " +
                    "return [KERNEL_Gpu(gpu,a,b), .. b.Download().Select(v => (int)v)];");
                break;
            case ("DecimalUtf8", "Format"):
                Bulk($"int K({element}[] x, byte[] y, int[] z) => DecimalUtf8.Format(x,y,z)",
                    $"{element}[] x = [{element}.MinValue, 0, 9, 10, 100000001, {element}.MaxValue];",
                    "int", "var y = new byte[x.Length * 20]; var z = new int[x.Length]; return [HOST_Simd(x,y,z), .. z, .. y.Select(v => (int)v)];",
                    "using var a = gpu.Upload(x); using var b = gpu.Upload(new byte[x.Length * 20]); using var z = gpu.Allocate<int>(x.Length); " +
                    "return [KERNEL_Gpu(gpu,a,b,z), .. z.Download(), .. b.Download().Select(v => (int)v)];");
                break;
            case ("BitOrder", _) or ("BitPacking", "Pack"):
                string order = Owner == "BitOrder" ? Name : "MostSignificantFirst";
                bool wide = element == "ulong";
                Bulk($"int K({element}[] x, byte[] y, byte[] z) => BitPacking.Pack(x, y, z, BitOrder.{order})",
                    $"{element}[] x = [{element}.MaxValue, 21, 13, 5]; byte[] y = [{(wide ? 64 : 32)}, 5, 4, 3]; const int n = {(wide ? 10 : 6)};",
                    "int", "var z = new byte[n]; return [HOST_Simd(x,y,z), .. z.Select(v => (int)v)];",
                    pair + "using var z = gpu.Allocate<byte>(n); return [KERNEL_Gpu(gpu,a,b,z), .. z.Download().Select(v => (int)v)];");
                break;
            case ("HalfOperation", _) or ("HalfMath", _):
                string op = Owner == "HalfOperation" ? Name : "Multiply";
                string range = Name == "ApplyRange" ? ", int start, int end" : "";
                string bounds = range.Length == 0 ? "" : ", 3, 254";
                string call = range.Length == 0 ? "Apply(x,y,z" : "ApplyRange(x,y,z,start,end";
                Bulk($"void K(Half[] x, Half[] y, Half[] z{range}) => HalfMath.{call}, HalfOperation.{op})",
                    "var x = Enumerable.Range(1,257).Select(i => (Half)(i / 8f)).ToArray(); var y = x.Reverse().ToArray();",
                    "Half", $"var z = new Half[x.Length]; HOST_Simd(x,y,z{bounds}); return z;",
                    pair + $"using var z = gpu.Upload(new Half[x.Length]); KERNEL_Gpu(gpu,a,b,z{bounds}); return z.Download();");
                break;
            case ("MatrixTile", _):
                Bulk("void K(sbyte[] x, sbyte[] y, int[] z) => MatrixTile.MultiplyTransposed(x,y,z)",
                    "var x = Enumerable.Range(0,1024).Select(i => (sbyte)i).ToArray(); var y = x.Reverse().ToArray();",
                    "int", "var z = new int[256]; HOST_Simd(x,y,z); return z;",
                    pair + "using var z = gpu.Allocate<int>(256); KERNEL_Gpu(gpu,a,b,z); return z.Download();");
                break;
            case ("PackedMath", "Dot"):
                string other = element switch { "byte" => "sbyte", "ushort" => "short", _ => element };
                Bulk($"int K({element}[] x, {other}[] y) => PackedMath.Dot(x,y)",
                    $"var x = Enumerable.Range(0,513).Select(i => ({element})(i-37)).ToArray(); var y = x.Select(i => ({other})(3-i)).ToArray();",
                    "int", "return [HOST_Simd(x,y)];", pair + "return [KERNEL_Gpu(gpu,a,b)];");
                break;
            case ("Reduce", "TopK"):
                Bulk("int K(int[] x, int[] y) => Reduce.TopK(x,y)",
                    "var x = Enumerable.Range(0,513).Select(i => (i * 31) % 19).ToArray();",
                    "int", "var y = new int[11]; return [HOST_Simd(x,y), .. y];",
                    "using var a = gpu.Upload(x); using var b = gpu.Allocate<int>(11); return [KERNEL_Gpu(gpu,a,b), .. b.Download()];");
                break;
            case ("Reduce", "SumBytes"):
                Bulk("long K(byte[] x) => Reduce.SumBytes(x)", "var x = Enumerable.Range(0,4099).Select(i => (byte)i).ToArray();",
                    "long", "return [HOST_Simd(x)];", "using var a = gpu.Upload(x); return [KERNEL_Gpu(gpu,a)];");
                break;
            case ("Reduce", "Extremum"):
                Bulk("int K(float[] x, int start, int end, bool maximum, ref float value) => Reduce.Extremum(x,start,end,maximum,ref value)",
                    floats, "float", """
                        float v = -2;
                        int i = HOST_Simd(x,0,n,true,ref v);
                        for (; i < n; i++) v = Math.Max(v, x[i]);
                        return [i, v];
                        """, """
                        using var a = gpu.Upload(x);
                        using var v = gpu.Upload(new float[] { -2 });
                        return [KERNEL_Gpu(gpu,a,0,n,true,v), v.Download()[0]];
                        """);
                break;
            case ("Memory", "PackGreaterThan"):
                Bulk("(int Next, int Written) K(float[] x, float[] y, float threshold, int start, int end, int written) => Memory.PackGreaterThan(x,y,threshold,start,end,written)",
                    floats, "float", """
                        var y = new float[n];
                        var (i,j) = HOST_Simd(x,y,7,0,n,0);
                        for (; i < n; i++) if (x[i] > 7) y[j++] = x[i];
                        return [i, j, .. y[..j]];
                        """, """
                        using var a = gpu.Upload(x);
                        using var b = gpu.Allocate<float>(n);
                        var (i,j) = KERNEL_Gpu(gpu,a,b,7,0,n,0);
                        return [i, j, .. b.Download()[..j]];
                        """);
                break;
            case ("Memory", "Transpose" or "Transposed"):
                bool copy = Name == "Transposed";
                Bulk(copy ? "float[,] K(float[,] x) => Memory.Transposed(x)" :
                    $"void K({element}[,] x, {element}[,] y) => Memory.Transpose(x,y)",
                    $"var x = new {element}[17,29]; for (int i=0;i<x.Length;i++) x[i/29,i%29] = i-13;",
                    element, copy ? "return HOST_Simd(x).Cast<float>().ToArray();" :
                    $"var y = new {element}[29,17]; HOST_Simd(x,y); return y.Cast<{element}>().ToArray();",
                    $"using var a = gpu.Upload(x); using var b = gpu.Allocate<{element}>(x.Length); KERNEL_Gpu(gpu,a,b,17,29); return b.Download();");
                break;
            case ("Memory", "Gather" or "GatherCoherent"):
                Bulk($"int K({element}[] x, int[] y, {element}[] z, int start, int end) => Memory.{Name}(x,y,z,start,end)",
                    $"const int n = 4111; var x = Enumerable.Range(0,n).Select(i => ({element})(i-1024)).ToArray(); var y = Enumerable.Range(0,n).Reverse().ToArray();",
                    element, $"var z = new {element}[n]; return [HOST_Simd(x,y,z,1,n), .. z];",
                    pair + $"using var z = gpu.Upload(new {element}[n]); return [KERNEL_Gpu(gpu,a,b,z,1,n), .. z.Download()];");
                break;
            case ("Memory", "MultiplyAddBlocks"):
                Bulk("int K(float[] x, float gain, float[] y, float[] z, int start, int end) => Memory.MultiplyAddBlocks(x,gain,y,z,start,end)",
                    floats + "var y = x.Reverse().ToArray();", "float", """
                        var z = new float[n];
                        for (int i = HOST_Simd(x,1.5f,y,z,0,n); i < n; i++) z[i] = x[i] * 1.5f + y[i];
                        return z;
                        """, pair + """
                        using var z = gpu.Allocate<float>(n);
                        if (KERNEL_Gpu(gpu,a,1.5f,b,z,0,n) != n) throw new InvalidOperationException("Incomplete device range");
                        return z.Download();
                        """);
                break;
            case ("Memory", "AddStreaming" or "AddBlocks" or "MultiplyHigh"):
                bool add = Name != "MultiplyHigh";
                string data = add ? floats : "const int n = 8192; var x = Enumerable.Range(0,n).Select(i => (short)(i*87)).ToArray(); ";
                string tail = add ? "x[i] + y[i]" : "(short)((x[i] * y[i]) >> 16)";
                Bulk($"int K({element}[] x, {element}[] y, {element}[] z, int start, int end) => Memory.{Name}(x,y,z,start,end)",
                    data + "var y = x.Reverse().ToArray();", element, $$"""
                        var z = new {{element}}[{{(Name == "AddStreaming" ? "1 << 21" : "n")}}];
                        for (int i = HOST_Simd(x,y,z,0,n); i < n; i++) z[i] = {{tail}};
                        return z[..n];
                        """, pair + $$"""
                        using var z = gpu.Allocate<{{element}}>(n);
                        if (KERNEL_Gpu(gpu,a,b,z,0,n) != n) throw new InvalidOperationException("Incomplete device range");
                        return z.Download();
                        """);
                break;
            default:
                return false;
        }

        return true;
    }
}
