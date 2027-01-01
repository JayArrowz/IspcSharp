global using IspcSharp.CompilerServices;
using System.ComponentModel;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp.CompilerServices;

/// <summary>CPU dispatch shared by the runtime and generated CPU kernels.</summary>
/// <remarks>Keep feature probes inlinable so the JIT can discard unsupported paths.
/// Only the processor-specific cost model needs a one-time initialization.</remarks>
[EditorBrowsable(EditorBrowsableState.Never)]
public static partial class SimdDispatch
{
    /// <summary>Can the loop combine complete gangs into a 512-bit block?</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWiden512<T>(int lanes) where T : unmanaged
        => Vector512.IsHardwareAccelerated && Vector512<T>.IsSupported && lanes < Vector512<T>.Count;

    /// <summary>Apply the stream cost model to generated pointwise loops.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenStream512<T>(int lanes) where T : unmanaged
        => CanWiden512<T>(lanes) && (Unsafe.SizeOf<T>() > 4 || !ProcessorPolicy.Settings.Prefer256BitStreams);

    /// <summary>Keep float offset maps at gang width where wider stores lost bandwidth.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenOffset512(int lanes)
        => CanWidenStream512<float>(lanes) && (lanes != 8 || !ProcessorPolicy.Settings.Prefer256BitOffsets);

    /// <summary>Xeon clamp loops prefer the unrolled 256-bit path, as do float offsets.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenClamp512(int lanes) => CanWidenOffset512(lanes);

    /// <summary>Choose the width for pointwise float multiply-add and saturating short addition.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenUpdate512<T>(int lanes) where T : unmanaged
        => CanWidenStream512<T>(lanes) &&
           (lanes != Vector256<T>.Count || !ProcessorPolicy.Settings.Prefer256BitUpdates);

    /// <summary>Clamp at native width, retaining the input on equal and unordered lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> ClampOrdered(Vector<float> value, Vector<float> lo, Vector<float> hi)
    {
        if (Avx512FGang())
            return ClampOrdered(value.AsVector512(), lo.AsVector512(), hi.AsVector512()).AsVector();
        if (AvxGang())
            return ClampOrdered(value.AsVector256(), lo.AsVector256(), hi.AsVector256()).AsVector();

        return Vector.ConditionalSelect(Vector.LessThan(value, lo), lo,
            Vector.ConditionalSelect(Vector.GreaterThan(value, hi), hi, value));
    }

    // The generated bounds are ordered literals. On x86 the second operand
    // wins unordered comparisons and equal zeros, just like the scalar branches.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> ClampOrdered(Vector512<float> value, Vector512<float> lo, Vector512<float> hi)
        => Avx512F.IsSupported ? Avx512F.Min(hi, Avx512F.Max(lo, value)) :
            Vector512.ConditionalSelect(Vector512.LessThan(value, lo), lo,
                Vector512.ConditionalSelect(Vector512.GreaterThan(value, hi), hi, value));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> ClampOrdered(Vector256<float> value, Vector256<float> lo, Vector256<float> hi)
        => Avx.IsSupported ? Avx.Min(hi, Avx.Max(lo, value)) :
            Vector256.ConditionalSelect(Vector256.LessThan(value, lo), lo,
                Vector256.ConditionalSelect(Vector256.GreaterThan(value, hi), hi, value));

    /// <summary>Keep dependent 32-bit integer products at gang width on Intel AVX-512.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenProducts512<T>(int lanes) where T : unmanaged
        => CanWidenStream512<T>(lanes) && !ProcessorPolicy.Settings.Prefer256BitProducts;

    /// <summary>Can the loop combine complete gangs into a 256-bit block?</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWiden256<T>(int lanes) where T : unmanaged
        => Vector256.IsHardwareAccelerated && Vector256<T>.IsSupported && lanes < Vector256<T>.Count;

    /// <summary>Use the unrolled 256-bit unsigned product loop when a wider host prefers native gangs.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool UseUnsignedProducts256(int lanes)
        => Vector256.IsHardwareAccelerated && (lanes < Vector256<uint>.Count ||
            (lanes == Vector256<uint>.Count && CanWidenStream512<uint>(lanes)));

    /// <summary>Only ARM64 benefits from clamping inactive scratch counters before the loop.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool ClampScratchCounters() => AdvSimdArm64Gang();

    /// <summary>Can the generated loop shift eight signed 64-bit lanes by independent counts?</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanWidenShifts512(int lanes)
        => CanWiden512<long>(lanes) && Avx512F.IsSupported;

    /// <summary>Generated radix expansion can unpack eight digits with SSE2.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool CanExpandDigits() => HasSse2();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UseWideByteSum()
        => CanUseAvx512BW() && (!CanUseAvx2() || !ProcessorPolicy.Settings.Prefer256BitByteSum);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UseWideStreams() => Vector512.IsHardwareAccelerated && !ProcessorPolicy.Settings.Prefer256BitStreams;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanDivideInt32()
        => Avx512FGang() || (Sse2.IsSupported && Vector<byte>.Count is 32 or 16) || AdvSimdArm64Gang();

    // A gang must match the register size exactly. Use bytes to express this
    // once for all element types. Split gathers are the AVX2 exception at 512 bits.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AdvSimdArm64Gang() => AdvSimd.Arm64.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AdvSimdGang() => AdvSimd.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx2Gang() => Avx2.IsSupported && Vector<byte>.Count == 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool ProbeSharedGathers() => Avx2Gang() && ProcessorPolicy.Settings.ProbeSharedGathers;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UnrollIndependentReads()
        => HasAdvSimdArm64() || (System.OperatingSystem.IsWindows() && Avx2Gang() && !Avx512F.IsSupported);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx2Gang128() => Avx2.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanSplitGather512() => Avx2.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512BWGang() => Avx512BW.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512CDGang() => Avx512CD.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512CDVLGang() => Avx512CD.VL.IsSupported && Vector<byte>.Count == 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512FGang() => Avx512F.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx512FVL() => Avx512F.VL.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AvxGang() => Avx.IsSupported && Vector<byte>.Count == 32;

    // The two comparisons won on Windows AVX2. Keep the signed-pi fold
    // on Linux and wider targets where it shortened both trig loops.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UseSplitTrigFold()
        => System.OperatingSystem.IsWindows() && Avx2Gang() && !Avx512F.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Sse2Gang() => Sse2.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Sse41Gang() => Sse41.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Ssse3Gang() => Ssse3.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool WasmGang() => PackedSimd.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool RdmGang() => Rdm.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512VbmiGang() => Avx512Vbmi.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512VbmiVLGang() => Avx512Vbmi.VL.IsSupported && Vector<byte>.Count == 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasPackedSimd() => PackedSimd.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512DQGang()
        => (Avx512DQ.IsSupported && Vector<byte>.Count == 64) ||
           (Avx512DQ.VL.IsSupported && Vector<byte>.Count is 16 or 32);

    // Fixed-size blocks and instructions that don't depend on the gang width.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AcceleratesVector() => Vector.IsHardwareAccelerated;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AcceleratesVector128() => Vector128.IsHardwareAccelerated;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ulong LowBits(ulong value, int width)
        => HasBmi2X64() ? Bmi2.X64.ZeroHighBits(value, (uint)width)
            : width == 64 ? value : value & ((1UL << width) - 1);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanStream() => Sse.IsSupported || AdvSimd.Arm64.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseAvx() => Vector256.IsHardwareAccelerated && Avx.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseAvx2() => Vector256.IsHardwareAccelerated && Avx2.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseAvx512BW() => Vector512.IsHardwareAccelerated && Avx512BW.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseAvx512F() => Vector512.IsHardwareAccelerated && Avx512F.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAdvSimd() => AdvSimd.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAdvSimdArm64() => AdvSimd.Arm64.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx2() => Avx2.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx512BW() => Avx512BW.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx512F() => Avx512F.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasBmi2() => Bmi2.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasBmi2X64() => Bmi2.X64.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasDp() => Dp.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasFastMultiplyAdd() => Fma.IsSupported || AdvSimd.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasFma() => Fma.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasPclmulqdq() => Pclmulqdq.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasSse() => Sse.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasSse2() => Sse2.IsSupported;

#if NET9_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvxVnni() => AvxVnni.IsSupported;
#endif

#if NET10_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvxVnniInt8() => AvxVnniInt8.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvxVnniInt16() => AvxVnniInt16.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanUseAvxVnniInt16V512() => Vector512.IsHardwareAccelerated && AvxVnniInt16.V512.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx10v1() => Avx10v1.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx10v2() => Avx10v2.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx10v2V512() => Avx10v2.V512.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool CanPackInt32() => (Avx512F.VL.IsSupported || HasAvx10v1()) && Vector<byte>.Count is 16 or 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512Vbmi2Gang() => Avx512Vbmi2.IsSupported && Vector<byte>.Count == 64;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512Vbmi2VLGang128() => Avx512Vbmi2.VL.IsSupported && Vector<byte>.Count == 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Avx512Vbmi2VLGang256() => Avx512Vbmi2.VL.IsSupported && Vector<byte>.Count == 32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvx512Vbmi2VL() => Avx512Vbmi2.VL.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool HasAvxVnniInt8V512() => AvxVnniInt8.V512.IsSupported;
#else
    internal static bool HasAvx10v2() => false;
    internal static bool HasAvx10v2V512() => false;
#endif

    /// <summary>Signed Q15 multiply-add with rounding and final saturation for generated short kernels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VShort MultiplyAddQ15(VShort acc, VShort a, VShort b)
    {
#if NET10_0_OR_GREATER
        if (Sve2Gang())
            return new(SveMultiplyAddQ15(acc.V, a.V, b.V));
#endif
        if (RdmGang())
        {
            return new(Rdm.MultiplyRoundedDoublingAndAddSaturateHigh(
                acc.V.AsVector128(), a.V.AsVector128(), b.V.AsVector128()).AsVector());
        }

        if (Avx512BWGang())
            return AddRounded(acc, Avx512BW.MultiplyHighRoundScale(a.V.AsVector512(), b.V.AsVector512()).AsVector());
        if (Avx2Gang())
            return AddRounded(acc, Avx2.MultiplyHighRoundScale(a.V.AsVector256(), b.V.AsVector256()).AsVector());
        if (Ssse3Gang())
            return AddRounded(acc, Ssse3.MultiplyHighRoundScale(a.V.AsVector128(), b.V.AsVector128()).AsVector());

        static VShort AddRounded(VShort c, Vector<short> product)
        {
            // PMULHRSW wraps +32768 to -32768 only for MinValue * MinValue.
            // Add that positive carry before saturation, even for negative c.
            var sign = new Vector<short>(short.MinValue);
            var overflow = Vector.Equals(product, sign);
            var corrected = Vector.Min(c.V, new Vector<short>(-1)) ^ sign;
            var normal = VShort.AddSaturate(c, new VShort(product));
            return new(Vector.ConditionalSelect(overflow, corrected, normal.V));
        }

        static Vector<int> Compute(Vector<int> c, Vector<int> x, Vector<int> y)
        {
            var sum = c + (((x * y) + new Vector<int>(16384)) >> 15);
            return Vector.Min(Vector.Max(sum, new Vector<int>(short.MinValue)), new Vector<int>(short.MaxValue));
        }

        return new(Vector.Narrow(
            Compute(Vector.WidenLower(acc.V), Vector.WidenLower(a.V), Vector.WidenLower(b.V)),
            Compute(Vector.WidenUpper(acc.V), Vector.WidenUpper(a.V), Vector.WidenUpper(b.V))));
    }

    // The inline feature check lets the JIT branch on the comparison directly.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AllEqual(Vector<int> value, int shared)
    {
        // Broadcast lane zero directly. The equality check and the scalar
        // table index can then be computed independently. Vector256.Shuffle
        // with zero indices uses VPERMD and slows mostly shared lookups.
        if (Avx2.IsSupported && Vector<int>.Count == 8)
        {
            var keys = value.AsVector256();
            return keys == Avx2.BroadcastScalarToVector256(keys.GetLower());
        }

        return Vector.EqualsAll(value, new Vector<int>(shared));
    }

    // Folding these checks early lets the .NET 11 JIT hoist constant shift
    // counts and biases out of generated loops.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<long> ShiftRightInt64(Vector<long> value, int count)
    {
        // AVX2 has no arithmetic shift for 64-bit lanes. Bias the sign
        // bit before a logical shift and remove the shifted bias afterwards.
        if (Avx2.IsSupported && !Avx512F.VL.IsSupported && Vector<long>.Count == 4)
        {
            count &= 63;
            var bias = new Vector<long>(long.MinValue);
            return Vector.ShiftRightLogical(value ^ bias, count) - new Vector<long>(long.MinValue >>> count);
        }

        return Vector.ShiftRightArithmetic(value, count);
    }

    // Keep the probes together with these instructions. Splitting them across
    // inlined helpers makes the AVX2 variable-shift loop spill both operands.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<ulong> ShiftUInt64(Vector<ulong> value, Vector<ulong> amount, bool left)
    {
        var counts = amount & new Vector<ulong>(63);
        // The ARM64 variable-shift loop needs both shifts inlined together.
        if (Vector<ulong>.Count == 2 && AdvSimd.Arm64.IsSupported)
        {
            var n = counts.AsVector128().AsInt64();
            return AdvSimd.ShiftLogical(value.AsVector128(), left ? n : -n).AsVector();
        }

        if (Avx512F.IsSupported && Vector<ulong>.Count == 8)
        {
            var x = value.AsVector512();
            var n = counts.AsVector512();
            return (left ? Avx512F.ShiftLeftLogicalVariable(x, n) : Avx512F.ShiftRightLogicalVariable(x, n)).AsVector();
        }

        if (Avx2.IsSupported && Vector<ulong>.Count == 4)
        {
            var x = value.AsVector256();
            var n = counts.AsVector256();
            return (left ? Avx2.ShiftLeftLogicalVariable(x, n) : Avx2.ShiftRightLogicalVariable(x, n)).AsVector();
        }

        return ShiftNarrowUInt64(value, counts, left);
    }

    // Keep the remaining narrow and software cases out of the AVX2 inlining budget.
    private static Vector<ulong> ShiftNarrowUInt64(Vector<ulong> value, Vector<ulong> counts, bool left)
    {
        if (Vector<ulong>.Count == 2)
        {
            var x = value.AsVector128();
            var n = counts.AsVector128();
            if (Avx2.IsSupported)
                return (left ? Avx2.ShiftLeftLogicalVariable(x, n) : Avx2.ShiftRightLogicalVariable(x, n)).AsVector();
        }

        return UnsignedLanes.ShiftPortable(value, counts, left);
    }

    // The fixed 64-byte tile dot pays for a horizontal reduction for every
    // output. Keep the AVX2 path on AVX-512BW machines without signed VNNI.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UseAvx2Tile()
#if NET10_0_OR_GREATER
        => Avx2.IsSupported && !AvxVnniInt8.IsSupported;
#else
        => Avx2.IsSupported;
#endif

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool UseCompressStore512() => CanUseAvx512F() &&
        (!CanUseAvx2() || !ProcessorPolicy.Settings.Prefer256BitStreams);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool WalkSparseBeforeCompress() => CanUseAvx2() && ProcessorPolicy.Settings.SparseWalk;

    internal static class ProcessorPolicy
    {
        // Cache cost hints once. All instruction dispatch still checks
        // the runtime's ISA support, including when features are disabled.
        internal readonly record struct Hints(int Samples, int MixedPer64, bool Prefer256BitStreams = false,
            bool SparseWalk = false, bool Prefer256BitProducts = false, bool Prefer256BitByteSum = false,
            bool Prefer256BitOffsets = false, bool Prefer256BitUpdates = false, bool ProbeSharedGathers = false);

        internal static readonly Hints Settings = Select();

        private static Hints Select()
        {
            if (VInt.LaneCount == 4 && !Vector512.IsHardwareAccelerated)
                return new(32, 0);
            if (!X86Base.IsSupported)
                return new(16, 10);

            var (maxLeaf, ebx, ecx, edx) = X86Base.CpuId(0, 0);
            // "GenuineIntel" in EBX, EDX, ECX. Query hardware even when
            // the runtime disables AVX-512 in a comparison run.
            if (maxLeaf >= 7 && ebx == 0x756e6547 && edx == 0x49656e69 &&
                ecx == 0x6c65746e && (X86Base.CpuId(7, 0).Ebx & (1 << 16)) != 0)
            {
                // The Xeon multiply chains are faster at 256 bits, even
                // though compression and saturating byte arithmetic benefit
                // from 512. SAD and single-add float maps also won at 256.
                return new(32, 0, Prefer256BitProducts: true, Prefer256BitByteSum: true,
                    Prefer256BitOffsets: true, ProbeSharedGathers: true);
            }

            // Zen 3 reaches break-even near 90% sharing. Use the family
            // and model ranges from LLVM compiler-rt's x86 CPU model.
            if (maxLeaf >= 1 && ebx == 0x68747541 && edx == 0x69746e65 && ecx == 0x444d4163)
            {
                int signature = X86Base.CpuId(1, 0).Eax;
                int family = ((signature >> 8) & 15) + ((signature >> 20) & 255);
                int model = ((signature >> 4) & 15) | ((signature >> 12) & 240);
                // On Zen 5, walking the set bits wins for sparse matches.
                // Dense batches still benefit from 512-bit compress stores.
                // EPYC 9V45 also favors YMM for SAXPY and signed saturating
                // adds. Keep other streams, shifts and byte sums wide.
                if (family == 0x1a && Avx512F.IsSupported)
                    return new(64, 10, SparseWalk: true, Prefer256BitUpdates: true);
                // The EPYC 9V74 is faster with the AVX2 sparse walk and
                // dense pack, and with native gangs for narrow element streams.
                // Check the ISA before model ranges that overlap on VMs.
                if (family == 0x19 && Avx512F.IsSupported)
                    return new(64, 10, Prefer256BitStreams: true);
                if (family == 0x19 && model is <= 0x0f or (>= 0x20 and <= 0x5f))
                    return new(16, 6);
            }

            return new(Avx512F.IsSupported ? 64 : 16, 10);
        }
    }
}
