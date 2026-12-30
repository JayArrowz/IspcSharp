using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Models;

/// <summary>Specialize the delimiter set at compile time. The inner loop has no
/// configuration loads or indirect calls. A single mask spans two AVX2 vectors.</summary>
internal static class StreamCpu
{
    public static bool Valid(IMethodSymbol method, IInvocationOperation call)
    {
        var args = call.Arguments.OrderBy(a => a.Parameter!.Ordinal).ToArray();
        if (method.Parameters.Length != 2 || method.ReturnType.SpecialType != SpecialType.System_Int32 ||
            args.Take(2).Where((a, i) => ManualPlan.Buffer(a.Value)?.Ordinal != i).Any() ||
            args.Skip(2).Any(a => !a.Value.ConstantValue.HasValue))
        {
            return false;
        }

        if (call.TargetMethod.Name == "CopyAscii")
            return true;
        byte[] values = [.. args.Skip(2).Take(6).Select(a => (byte)a.Value.ConstantValue.Value!)];
        return values[0] != values[1] && !values.Skip(2).Any(v => v == values[0] || v == values[1]);
    }

    public static void Emit(StringBuilder code, MethodDeclarationSyntax method, IInvocationOperation call, bool parallel, int unroll)
    {
        string name = method.Identifier.ValueText;
        string helper = "__Stream_" + name;
        var args = call.Arguments.OrderBy(a => a.Parameter!.Ordinal).ToArray();
        bool quoted = call.TargetMethod.Name == "FilterQuoted";
        bool exact = quoted && args[8].Value.ConstantValue.Value is true;
        string run = quoted && exact ? "Exact" : "Run";
        string input = method.ParameterList.Parameters[0].Identifier.Text;
        string output = method.ParameterList.Parameters[1].Identifier.Text;
        string access = string.Join(" ", method.Modifiers.Select(m => m.Text));
        _ = code.AppendLine("/// <summary>Run the specialized byte stream.</summary>")
            .AppendLine($"{access} int {name}_Simd{method.ParameterList} => {helper}.Apply({input}, {output});");
        if (parallel && quoted)
        {
            _ = code.AppendLine("/// <summary>Compute chunk offsets and compact into disjoint output ranges.</summary>")
                .AppendLine($"{access} int {name}_ParallelSimd(ReadOnlyMemory<byte> input, Memory<byte> output) => {helper}.ParallelApply(input, output);");
        }

        string source = quoted ? Quoted.Replace("$run", run).Replace("$pair", unroll == 1 ? "" : Pair)
            + (parallel || exact ? Exact : "") + (parallel ? Parallel : "") : Ascii;
        foreach (var arg in args.Skip(2).Where(a => a.Parameter!.Type.SpecialType == SpecialType.System_Byte))
            source = source.Replace("$" + arg.Parameter!.Name, arg.Value.ConstantValue.Value!.ToString());
        _ = code.AppendLine($"private static class {helper}").AppendLine("{").AppendLine(source).AppendLine("}");
    }

    private const string Ascii = """
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Apply(ReadOnlySpan<short> input, Span<byte> output)
        {
            if (output.Length < input.Length)
                throw new ArgumentException("Use a full-size buffer.");
            int i = 0;
            if (input.Length >= VByte.LaneCount)
            {
                while (i < input.Length)
                {
                    int index = Math.Min(i, input.Length - VByte.LaneCount);
                    var lo = VShort.Load(input, index);
                    var hi = VShort.Load(input, index + VShort.LaneCount);
                    if (!global::System.Numerics.Vector.EqualsAll(((lo | hi) & (short)-128).V, global::System.Numerics.Vector<short>.Zero))
                        break;
                    var data = VByte.Narrow(lo, hi);
                    if (((data < $minimum) | VByte.Eq(data, $exceptA) | VByte.Eq(data, $exceptB)).Any())
                        break;
                    data.Store(output, index);
                    i = index + VByte.LaneCount;
                }
            }
            for (; i < input.Length; i++)
            {
                short value = input[i];
                if (value < $minimum || value >= 128 || value == $exceptA || value == $exceptB)
                    break;
                output[i] = (byte)value;
            }
            return i;
        }
        """;

    private const string Quoted = """
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong Matches(VByte low, VByte high, byte c) =>
            VByte.Eq(low, c).ToBitmask() | (VByte.Eq(high, c).ToBitmask() << 32);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong Removed(VByte data) =>
            (VByte.Eq(data, $a) | VByte.Eq(data, $b) | VByte.Eq(data, $c) | VByte.Eq(data, $d)).ToBitmask();

        // Mask off an incoming escaped character. Adding the first bit of each run of
        // backslashes carries into the bit following the run. An odd-length run ends
        // on the opposite parity from its start. Width is always even.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong Quotes(ulong quotes, ulong slashes, ref ulong carry, int width)
        {
            const ulong Even = 0x5555555555555555;
            quotes &= ~carry;
            slashes &= ~carry;
            ulong starts = slashes & ~(slashes << 1);
            ulong fromEven = unchecked(slashes + (starts & Even));
            ulong fromOdd = unchecked(slashes + (starts & ~Even));
            carry = width == 64 ? (fromOdd < slashes ? 1UL : 0UL) : fromOdd >> width;
            ulong escaped = ((fromEven & ~Even) | (fromOdd & Even)) & ~slashes;
            return quotes & ~escaped;
        }


        public static int Apply(ReadOnlySpan<byte> input, Span<byte> output)
        {
            Check(input, output);
            ulong inside = 0, carry = 0;
            return $run(input, output, ref inside, ref carry);
        }

        private static void Check(ReadOnlySpan<byte> input, Span<byte> output)
        {
            if (output.Length < input.Length || (input.Overlaps(output, out int offset) && offset != 0))
                throw new ArgumentException("Use a separate full-size buffer or filter in place.");
        }

        private static int Run(ReadOnlySpan<byte> input, Span<byte> output, ref ulong inside, ref ulong carry)
        {
            int i = 0, written = 0, width = VByte.LaneCount;
            ulong insideMask = inside, escape = carry;
            $pair
            for (; i <= input.Length - width; i += width)
            {
                var data = VByte.Load(input, i);
                ulong quotes = VByte.Eq(data, $quote).ToBitmask();
                ulong slashes = VByte.Eq(data, $escape).ToBitmask();
                quotes = Quotes(quotes, slashes, ref escape, width);
                ulong prefix = LaneBits.PrefixXor(quotes) ^ insideMask;
                insideMask = unchecked(0UL - ((prefix >> (width - 1)) & 1));
                written += Memory.PackedStoreBits(output, written, data, prefix | ~Removed(data), allowScratch: true);
            }
            bool inString = insideMask != 0;
            for (; i < input.Length; i++)
            {
                byte b = input[i];
                if (escape != 0) escape = 0;
                else if (b == $escape) escape = 1;
                else if (b == $quote) inString = !inString;
                if (!inString && (b == $a || b == $b || b == $c || b == $d)) continue;
                output[written++] = b;
            }
            inside = inString ? ulong.MaxValue : 0UL;
            carry = escape;
            return written;
        }
        """;

    private const string Pair = """
            // Combine two 32-byte vectors into one quote-parity calculation on AVX2.
            // Both loads precede either store, including for in-place minification.
            if (width == 32)
            {
                for (; i <= input.Length - 64; i += 64)
                {
                    var low = VByte.Load(input, i);
                    var high = VByte.Load(input, i + 32);
                    ulong quotes = Matches(low, high, $quote);
                    ulong slashes = Matches(low, high, $escape);
                    if ((slashes | escape) != 0) quotes = Quotes(quotes, slashes, ref escape, 64);
                    ulong prefix = LaneBits.PrefixXor(quotes) ^ insideMask;
                    insideMask = unchecked((ulong)((long)prefix >> 63));
                    ulong keep = prefix | ~(Removed(low) | (Removed(high) << 32));
                    written += Memory.PackedStoreBits(output, written, low, keep, allowScratch: true);
                    written += Memory.PackedStoreBits(output, written, high, keep >> 32, allowScratch: true);
                }
            }
        """;

    private const string Exact = """
        private static int Exact(ReadOnlySpan<byte> input, Span<byte> output, ref ulong inside, ref ulong carry)
        {
            // Stage whole blocks so the caller's suffix stays intact. A multiple
            // of 64 ensures only the final chunk can reach the scalar tail.
            Span<byte> scratch = stackalloc byte[4096];
            int written = 0;
            while (!input.IsEmpty)
            {
                int n = Math.Min(input.Length, scratch.Length);
                int count = Run(input[..n], scratch, ref inside, ref carry);
                scratch[..count].CopyTo(output[written..]);
                written += count;
                input = input[n..];
            }
            return written;
        }
        """;

    // Model each chunk as two counts (outside/inside) and a parity bit.
    // A suffix of escapes is independent of quote state. Propagate it first,
    // including the case where an entire chunk consists of escape bytes.
    private const string Parallel = """
        public static int ParallelApply(ReadOnlyMemory<byte> input, Memory<byte> output)
        {
            Check(input.Span, output.Span);
            const int chunk = 65536;
            if (input.Length <= chunk || input.Span.Overlaps(output.Span))
                return Apply(input.Span, output.Span);
            int blocks = 1 + (input.Length - 1) / chunk;
            var state = new (ulong carry, ulong inside, int outsideCount, int insideCount, int offset)[blocks];
            global::System.Threading.Tasks.Parallel.For(0, blocks - 1, k =>
            {
                var part = input.Span.Slice(k * chunk, chunk);
                int end = chunk;
                while (end > 0 && part[end - 1] == $escape) end--;
                state[k + 1].carry = end == 0 ? 2UL : (ulong)(end & 1);
            });
            for (int k = 1; k < blocks; k++)
                if (state[k].carry == 2) state[k].carry = state[k - 1].carry;

            global::System.Threading.Tasks.Parallel.For(0, blocks - 1, k =>
            {
                var part = input.Span.Slice(k * chunk, chunk);
                ulong carry = state[k].carry, inside = 0;
                int width = VByte.LaneCount, outsideCount = chunk, insideCount = chunk;
                for (int i = 0; i < chunk; i += width)
                {
                    var data = VByte.Load(part, i);
                    ulong quotes = Quotes(VByte.Eq(data, $quote).ToBitmask(), VByte.Eq(data, $escape).ToBitmask(), ref carry, width);
                    ulong prefix = LaneBits.PrefixXor(quotes) ^ inside;
                    inside = unchecked(0UL - ((prefix >> (width - 1)) & 1));
                    ulong remove = Removed(data);
                    outsideCount -= global::System.Numerics.BitOperations.PopCount(remove & ~prefix);
                    insideCount -= global::System.Numerics.BitOperations.PopCount(remove & prefix);
                }
                state[k].inside = inside;
                state[k].outsideCount = outsideCount;
                state[k].insideCount = insideCount;
            });
            ulong incoming = 0;
            int written = 0;
            for (int k = 0; k < blocks; k++)
            {
                state[k].offset = written;
                written += incoming == 0 ? state[k].outsideCount : state[k].insideCount;
                ulong parity = state[k].inside;
                state[k].inside = incoming;
                incoming ^= parity;
            }
            global::System.Threading.Tasks.Parallel.For(0, blocks, k =>
            {
                var start = state[k];
                var part = input.Span.Slice(k * chunk, Math.Min(chunk, input.Length - k * chunk));
                int count = Exact(part, output.Span.Slice(start.offset), ref start.inside, ref start.carry);
                if (k == blocks - 1) written += count;
            });
            return written;
        }
        """;
}
