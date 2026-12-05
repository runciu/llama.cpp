// ggml-nf4dq.c: reference implementation.
//
// Correctness first, speed later. Nothing here is SIMD or CUDA. The point of
// this file is to establish that the format round-trips to the expected error,
// so that a fast path has something to be checked against.

#include "ggml-nf4dq.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>

// The int8 codebook: NF4 levels on a 1/127 grid. The CUDA path uses these so
// it can dp4a; the CPU reference uses the same values so the two are
// bit-identical. Measured cost of the rounding to int8: 0.088714 -> 0.088922
// on kurtosis-1.4 data, 0.101801 -> 0.102338 with 16-sigma outliers.
const int8_t NF4DQ_I8[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0, 10, 20, 31, 43, 56, 71, 92, 127,
};

const float NF4DQ_LEVELS[16] = {
    -1.0f,               -0.6961928009986877f, -0.5250730514526367f,
    -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f,
    -0.09105003625154495f, 0.0f,
     0.07958029955625534f, 0.16093020141124725f,  0.24611230194568634f,
     0.33791524171829224f, 0.44070982933044434f,  0.5626170039176941f,
     0.7229568362236023f,  1.0f,
};

// Sub-block scale levels: absmax_subblock / absmax_superblock. Fitted by
// Lloyd-Max, top level pinned to 1.0 (one sub-block attains it by definition).
//
// Fitted on a MIX of outlier-free and 16-sigma-outlier data. Do not re-fit on
// outlier-free data alone. A version that did spanned only 0.3355 to 1.0 and
// failed badly whenever a superblock contained an extreme weight: the other
// sub-blocks then have ratios near 0.06, clamp to the 0.3355 floor, and their
// weights collapse into the lowest NF4 levels. Measured 0.139 against 0.101
// for this codebook on outlier data. Real transformer weights measured max/std
// of 15.4 and 16.8, so that regime is the normal case, not an edge.
//
// A model with a different outlier profile may want a different floor. The
// diagnostic is the distribution of sc[] indices: significant mass in bin 0
// means the floor is too high for that model.
const float NF4DQ_SCALE_LEVELS[16] = {
    0.1126f, 0.1387f, 0.1647f, 0.1973f, 0.2485f, 0.3740f, 0.4436f, 0.4997f,
    0.5505f, 0.5998f, 0.6500f, 0.7036f, 0.7624f, 0.8286f, 0.9051f, 1.0000f,
};

static float nf4dq_scale_bounds[15];

// Midpoints between adjacent levels. A value is assigned to the level whose
// cell it falls in, which for a monotonic codebook is nearest-neighbour.
static float nf4dq_boundaries[15];
static int   nf4dq_boundaries_ready = 0;

static void nf4dq_init_boundaries(void) {
    if (nf4dq_boundaries_ready) return;
    for (int i = 0; i < 15; i++) {
        nf4dq_boundaries[i] = ((float) NF4DQ_I8[i] + (float) NF4DQ_I8[i + 1])
                              * 0.5f / 127.0f;
        nf4dq_scale_bounds[i] =
            (NF4DQ_SCALE_LEVELS[i] + NF4DQ_SCALE_LEVELS[i + 1]) * 0.5f;
    }
    nf4dq_boundaries_ready = 1;
}

// Mirrors torch.bucketize(v, boundaries, right=False): the index of the first
// boundary >= v, which equals the count of boundaries strictly less than v.
// Ties land on the upper level in both implementations.
static inline uint8_t nf4dq_nearest(float v) {
    uint8_t i = 0;
    while (i < 15 && v > nf4dq_boundaries[i]) i++;
    return i;
}

static inline uint8_t nf4dq_nearest_scale(float r) {
    uint8_t i = 0;
    while (i < 15 && r > nf4dq_scale_bounds[i]) i++;
    return i;
}

// ---------------------------------------------------------------- fp16
// ggml's conversion, not a local copy: better tested, and possibly
// hardware-accelerated.

#include "ggml-impl.h"

#define fp32_to_fp16(x) GGML_FP32_TO_FP16(x)
#define fp16_to_fp32(x) GGML_FP16_TO_FP32(x)

// ---------------------------------------------------------------- quantise
//
// Both superblock sizes share one encoder and one decoder. Everything that
// defines the format lives at sub-block granularity: 32 weights, a 4-bit
// scale index, the low/high nibble packing. The superblock only decides how
// many sub-blocks one fp16 super-scale covers, so it is a parameter, not a
// second implementation. Keeping one body also means the 1024 path cannot
// drift away from the measurements in docs/nf4dq-design.md while nobody is
// looking.

#define NF4DQ_MAX_NSUB (1024 / NF4DQ_SUB)

static void nf4dq_encode_block(const float * restrict xb, int nsub,
                               uint8_t * restrict qs, uint8_t * restrict sc,
                               ggml_half * restrict d, uint8_t * restrict pad) {
    // Level 1: absmax per sub-block, and the superblock's largest.
    float absmax[NF4DQ_MAX_NSUB];
    float max_absmax = 0.0f;

    for (int s = 0; s < nsub; s++) {
        float m = 0.0f;
        for (int j = 0; j < NF4DQ_SUB; j++) {
            const float a = fabsf(xb[s * NF4DQ_SUB + j]);
            if (a > m) m = a;
        }
        absmax[s] = m;
        if (m > max_absmax) max_absmax = m;
    }

    // Fold the codebook's /127 into the stored scale, as IQ4_NL does, so
    // neither the CPU nor the CUDA decode path needs a division.
    *d = fp32_to_fp16(max_absmax / 127.0f);

    // Read the super-scale back through fp16 before using it. The decoder
    // only ever sees the rounded value, so the encoder must quantise against
    // the same number or the two disagree by the rounding error.
    const float d_eff = fp16_to_fp32(*d);

    pad[0] = pad[1] = 0;                       // deterministic files
    memset(sc, 0, (size_t)(nsub / 2));
    memset(qs, 0, (size_t)(nsub * (NF4DQ_SUB / 2)));

    // Level 2: each sub-block absmax as a fraction of the superblock's,
    // mapped to a 16-entry codebook and packed two indices per byte.
    for (int s = 0; s < nsub; s++) {
        const float ratio = (d_eff > 0.0f)
                            ? (absmax[s] / (d_eff * 127.0f)) : 0.0f;
        const uint8_t si = nf4dq_nearest_scale(ratio);
        if ((s & 1) == 0) sc[s >> 1] |= si;
        else              sc[s >> 1] |= (uint8_t)(si << 4);

        // Weights are quantised against the reconstructed sub-block scale,
        // for the same reason as above: quantise against what the decoder
        // will use. d_eff already carries the /127, so the reconstruction is
        // I8[idx] * d_eff * SCALE[si] and the grid being quantised against is
        // that same grid.
        const float scale = d_eff * 127.0f * NF4DQ_SCALE_LEVELS[si];
        const float inv   = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        for (int j = 0; j < NF4DQ_SUB; j++) {
            const int     pos = s * NF4DQ_SUB + j;
            const float   v   = (inv > 0.0f) ? xb[pos] * inv : 0.0f;
            const uint8_t idx = nf4dq_nearest(v);

            // ggml packing: within a 32-element sub-block, byte b holds
            // element b in the low nibble and element b+16 in the high
            // nibble. NOT interleaved. get_int_from_table_16 in the CUDA
            // vec_dot depends on this exact layout.
            const int byte = s * (NF4DQ_SUB / 2) + (j & 15);
            if (j < 16) qs[byte] |= idx;
            else        qs[byte] |= (uint8_t)(idx << 4);
        }
    }
}

static void nf4dq_decode_block(const uint8_t * restrict qs,
                               const uint8_t * restrict sc,
                               ggml_half dh, int nsub, float * restrict yb) {
    const float d = fp16_to_fp32(dh);          // already carries the /127

    for (int s = 0; s < nsub; s++) {
        const uint8_t sbyte = sc[s >> 1];
        const uint8_t si    = ((s & 1) == 0) ? (sbyte & 0x0F) : (sbyte >> 4);
        const float scale   = d * NF4DQ_SCALE_LEVELS[si];

        for (int j = 0; j < NF4DQ_SUB; j++) {
            const int pos = s * NF4DQ_SUB + j;
            const uint8_t byte = qs[s * (NF4DQ_SUB / 2) + (j & 15)];
            const uint8_t idx  = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            // I8 grid, matching vec_dot_nf4dq_q8_1 exactly.
            yb[pos] = (float) NF4DQ_I8[idx] * scale;
        }
    }
}

void quantize_row_nf4dq_ref(const float * restrict x, block_nf4dq * restrict y,
                            int64_t k) {
    assert(k % QK_NF4DQ == 0);
    nf4dq_init_boundaries();

    const int64_t nb = k / QK_NF4DQ;
    for (int64_t i = 0; i < nb; i++) {
        nf4dq_encode_block(x + i * QK_NF4DQ, NF4DQ_NSUB,
                           y[i].qs, y[i].sc, &y[i].d, y[i].pad);
    }
}

void quantize_row_nf4dq512_ref(const float * restrict x,
                               block_nf4dq512 * restrict y, int64_t k) {
    assert(k % QK_NF4DQ512 == 0);
    nf4dq_init_boundaries();

    const int64_t nb = k / QK_NF4DQ512;
    for (int64_t i = 0; i < nb; i++) {
        nf4dq_encode_block(x + i * QK_NF4DQ512, NF4DQ512_NSUB,
                           y[i].qs, y[i].sc, &y[i].d, y[i].pad);
    }
}

// -------------------------------------------------------------- dequantise

void dequantize_row_nf4dq(const block_nf4dq * restrict x, float * restrict y,
                          int64_t k) {
    assert(k % QK_NF4DQ == 0);
    const int64_t nb = k / QK_NF4DQ;
    for (int64_t i = 0; i < nb; i++) {
        nf4dq_decode_block(x[i].qs, x[i].sc, x[i].d, NF4DQ_NSUB,
                           y + i * QK_NF4DQ);
    }
}

void dequantize_row_nf4dq512(const block_nf4dq512 * restrict x,
                             float * restrict y, int64_t k) {
    assert(k % QK_NF4DQ512 == 0);
    const int64_t nb = k / QK_NF4DQ512;
    for (int64_t i = 0; i < nb; i++) {
        nf4dq_decode_block(x[i].qs, x[i].sc, x[i].d, NF4DQ512_NSUB,
                           y + i * QK_NF4DQ512);
    }
}

// ------------------------------------------------------------------- gate

static float nf4dq_rt_error(const float * x, const float * r, int64_t k) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < k; i++) {
        const double e = (double)x[i] - (double)r[i];
        num += e * e;
        den += (double)x[i] * (double)x[i];
    }
    return (den > 0.0) ? (float)sqrt(num / den) : 0.0f;
}

float nf4dq_roundtrip_error(const float * x, int64_t k) {
    const int64_t nb = k / QK_NF4DQ;
    block_nf4dq * q = (block_nf4dq *)malloc((size_t)nb * sizeof(block_nf4dq));
    float * r = (float *)malloc((size_t)k * sizeof(float));
    if (!q || !r) { free(q); free(r); return -1.0f; }

    quantize_row_nf4dq_ref(x, q, k);
    dequantize_row_nf4dq(q, r, k);
    const float e = nf4dq_rt_error(x, r, k);

    free(q); free(r);
    return e;
}

float nf4dq512_roundtrip_error(const float * x, int64_t k) {
    const int64_t nb = k / QK_NF4DQ512;
    block_nf4dq512 * q =
        (block_nf4dq512 *)malloc((size_t)nb * sizeof(block_nf4dq512));
    float * r = (float *)malloc((size_t)k * sizeof(float));
    if (!q || !r) { free(q); free(r); return -1.0f; }

    quantize_row_nf4dq512_ref(x, q, k);
    dequantize_row_nf4dq512(q, r, k);
    const float e = nf4dq_rt_error(x, r, k);

    free(q); free(r);
    return e;
}

// ---------------------------------------------------------- row wrapper
// The entry point ggml_quantize_chunk calls. Kept here rather than in the
// integration patch so the standalone build exercises the same code path.

size_t quantize_nf4dq(const float * restrict src, void * restrict dst,
                      int64_t nrow, int64_t n_per_row) {
    if (n_per_row % QK_NF4DQ) return 0;   // caller must check; 0 means refused
    const size_t row_size = (size_t)(n_per_row / QK_NF4DQ) * sizeof(block_nf4dq);
    char * qrow = (char *) dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_nf4dq_ref(src, (block_nf4dq *) qrow, n_per_row);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t) nrow * row_size;
}

size_t quantize_nf4dq512(const float * restrict src, void * restrict dst,
                         int64_t nrow, int64_t n_per_row) {
    if (n_per_row % QK_NF4DQ512) return 0;
    const size_t row_size =
        (size_t)(n_per_row / QK_NF4DQ512) * sizeof(block_nf4dq512);
    char * qrow = (char *) dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_nf4dq512_ref(src, (block_nf4dq512 *) qrow, n_per_row);
        src  += n_per_row;
        qrow += row_size;
    }
    return (size_t) nrow * row_size;
}

// ------------------------------------------------------- CPU vec_dot
// Dot product of one NF4DQ row against a Q8_0-quantised activation row.
//
// Q8_0 blocks are 32 elements and an NF4DQ sub-block is also 32 weights, so
// they align one to one: sub-block s pairs with q8 block s. This is the same
// alignment IQ4_NL relies on, and it is why Q8_0 is the right vec_dot_type.
//
// Scalar and unvectorised. This exists so CPU inference runs as a correctness
// gate; the performance path is vec_dot_nf4dq_q8_1 in CUDA.

#include "ggml-common.h"

static float nf4dq_dot_block(const uint8_t * restrict qs,
                             const uint8_t * restrict sc, ggml_half dh,
                             int nsub, const block_q8_0 * restrict y) {
    const float d = fp16_to_fp32(dh);          // already carries the /127
    float sumf = 0.0f;

    for (int s = 0; s < nsub; s++) {
        const uint8_t sbyte = sc[s >> 1];
        const uint8_t si    = (s & 1) ? (sbyte >> 4) : (sbyte & 0x0F);

        const block_q8_0 * yb = &y[s];         // one q8_0 block per sub-block

        int sumi = 0;
        for (int j = 0; j < NF4DQ_SUB; j++) {
            const uint8_t byte = qs[s * (NF4DQ_SUB / 2) + (j & 15)];
            const uint8_t idx  = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            sumi += (int) NF4DQ_I8[idx] * (int) yb->qs[j];
        }

        sumf += d * NF4DQ_SCALE_LEVELS[si] * fp16_to_fp32(yb->d) * sumi;
    }

    return sumf;
}

void ggml_vec_dot_nf4dq_q8_0(int n, float * restrict s, size_t bs,
                             const void * restrict vx, size_t bx,
                             const void * restrict vy, size_t by, int nrc) {
    (void) bs; (void) bx; (void) by; (void) nrc;

    const block_nf4dq * restrict x = (const block_nf4dq *) vx;
    const block_q8_0  * restrict y = (const block_q8_0  *) vy;

    const int nb = n / QK_NF4DQ;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        sumf += nf4dq_dot_block(x[i].qs, x[i].sc, x[i].d, NF4DQ_NSUB,
                                &y[i * NF4DQ_NSUB]);
    }

    *s = sumf;
}

void ggml_vec_dot_nf4dq512_q8_0(int n, float * restrict s, size_t bs,
                                const void * restrict vx, size_t bx,
                                const void * restrict vy, size_t by, int nrc) {
    (void) bs; (void) bx; (void) by; (void) nrc;

    const block_nf4dq512 * restrict x = (const block_nf4dq512 *) vx;
    const block_q8_0     * restrict y = (const block_q8_0     *) vy;

    const int nb = n / QK_NF4DQ512;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        sumf += nf4dq_dot_block(x[i].qs, x[i].sc, x[i].d, NF4DQ512_NSUB,
                                &y[i * NF4DQ512_NSUB]);
    }

    *s = sumf;
}
