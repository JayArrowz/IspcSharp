// Optional native kernels for instructions unavailable in the managed runtime.
// Compile only the individual kernels for the wider ISA, never the dispatcher.
#include <stdint.h>
#include <stddef.h>

#if defined(__linux__) && defined(__x86_64__)
#include <asm/prctl.h>
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <string.h>

int ispcsharp_madd52_supported(void) {
    return __builtin_cpu_supports("avx512ifma") != 0;
}

int ispcsharp_decimal_supported(void) {
    return ispcsharp_madd52_supported();
}

__attribute__((target("avx512ifma")))
void ispcsharp_madd52(int64_t *acc, const int64_t *a, const int64_t *b, int lanes, int high) {
    __mmask8 mask = (__mmask8)((1u << lanes) - 1);
    __m512i z = _mm512_maskz_loadu_epi64(mask, acc);
    __m512i x = _mm512_maskz_loadu_epi64(mask, a);
    __m512i y = _mm512_maskz_loadu_epi64(mask, b);
    z = high ? _mm512_madd52hi_epu64(z, x, y) : _mm512_madd52lo_epu64(z, x, y);
    _mm512_mask_storeu_epi64(acc, mask, z);
}

// Eight decimal digits from the fractional parts of n / 10^k. For n < 10^8
// the reciprocal's rounding error is smaller than the bias of one input unit.
__attribute__((target("avx512ifma")))
static inline uint64_t eight_digits(uint32_t n) {
    const uint64_t unit = 1ULL << 52;
    __m512i r = _mm512_setr_epi64(unit/100000000, unit/10000000, unit/1000000,
        unit/100000, unit/10000, unit/1000, unit/100, unit/10);
    __m512i fraction = _mm512_madd52lo_epu64(r, r, _mm512_set1_epi64(n));
    __m512i ascii = _mm512_madd52hi_epu64(_mm512_set1_epi64('0'), fraction, _mm512_set1_epi64(10));
    return (uint64_t)_mm_cvtsi128_si64(_mm512_cvtepi64_epi8(ascii));
}

// The managed entry point has checked output capacity and disjointness.
__attribute__((target("avx512ifma")))
int ispcsharp_decimal(const uint8_t *src, int count, int size, int sign, uint8_t *dst, int *ends) {
    int at = 0;
    for (int i = 0; i < count; i++, src += size) {
        uint64_t v = 0;
        if (size == 4) {
            uint32_t word;
            memcpy(&word, src, 4);
            v = sign ? (uint64_t)(int64_t)(int32_t)word : word;
        } else {
            memcpy(&v, src, 8);
        }
        if (sign && (v >> 63)) {
            dst[at++] = '-';
            v = 0 - v;
        }
        uint64_t suffix[2];
        int groups = 0;
        while (v >= 100000000) {
            suffix[groups++] = eight_digits(v % 100000000);
            v /= 100000000;
        }
        uint64_t digits = eight_digits((uint32_t)v);
        uint64_t nonzero = digits ^ 0x3030303030303030ULL;
        int skip = nonzero ? __builtin_ctzll(nonzero) / 8 : 7;
        memcpy(dst + at, (const uint8_t *)&digits + skip, 8 - skip);
        at += 8 - skip;
        while (groups) {
            memcpy(dst + at, &suffix[--groups], 8);
            at += 8;
        }
        ends[i] = at;
    }
    return at;
}

int ispcsharp_fp16_supported(void) {
    return __builtin_cpu_supports("avx512fp16") != 0;
}

__attribute__((target("avx512fp16")))
void ispcsharp_fp16(const uint16_t *a, const uint16_t *b, uint16_t *out, int n, int op) {
    for (int i = 0; i < n; i += 32) {
        __m512h x = _mm512_loadu_ph(a + i);
        __m512h y = _mm512_loadu_ph(b + i);
        __m512h z = op == 0 ? _mm512_add_ph(x, y) : op == 1 ? _mm512_sub_ph(x, y) :
                    op == 2 ? _mm512_mul_ph(x, y) : _mm512_div_ph(x, y);
        _mm512_storeu_ph(out + i, z);
    }
}

// Request the extended state only on first use. A VM or the OS may deny it.
int ispcsharp_amx_supported(void) {
    unsigned int a, b, c, d;
    const unsigned int features = (1u << 24) | (1u << 25); // AMX-TILE, AMX-INT8
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features)
        return 0;
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18UL) == 0;
}

// C[16,16] = A[16,64] * transpose(B[16,64]). The second source tile
// interleaves groups of four consecutive bytes from each right-hand row.
__attribute__((target("amx-tile,amx-int8")))
void ispcsharp_amx(const int8_t *a, const int8_t *b, int32_t *out) {
    static const struct {
        uint8_t palette, start_row, reserved[14];
        uint16_t columns[16];
        uint8_t rows[16];
    } config __attribute__((aligned(64))) = {
        .palette = 1, .columns = {64,64,64}, .rows = {16,16,16}
    };
    _Static_assert(sizeof(config) == 64, "tile configuration size");
    int8_t packed[16][64] __attribute__((aligned(64)));
    for (int k = 0; k < 16; ++k)
        for (int j = 0; j < 16; ++j)
            __builtin_memcpy(&packed[k][4*j], &b[j*64 + k*4], 4);
    _tile_loadconfig(&config);
    _tile_loadd(1, a, 64);
    _tile_loadd(2, packed, 64);
    _tile_zero(0);
    _tile_dpbssd(0, 1, 2);
    _tile_stored(0, out, 64);
    _tile_release();
}
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

int ispcsharp_fp16_supported(void) {
#if defined(__APPLE__)
    int enabled = 0;
    size_t size = sizeof(enabled);
    return sysctlbyname("hw.optional.arm.FEAT_FP16", &enabled, &size, NULL, 0) == 0 && enabled;
#else
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDHP) != 0;
#endif
}

void ispcsharp_fp16(const uint16_t *a, const uint16_t *b, uint16_t *out, int n, int op) {
    for (int i = 0; i < n; i += 8) {
        float16x8_t x = vreinterpretq_f16_u16(vld1q_u16(a + i));
        float16x8_t y = vreinterpretq_f16_u16(vld1q_u16(b + i));
        float16x8_t z = op == 0 ? vaddq_f16(x, y) : op == 1 ? vsubq_f16(x, y) :
                        op == 2 ? vmulq_f16(x, y) : vdivq_f16(x, y);
        vst1q_u16(out + i, vreinterpretq_u16_f16(z));
    }
}
#else
#error "No native kernels for this target"
#endif
