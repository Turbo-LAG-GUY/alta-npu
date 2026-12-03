/* gemm_desc.h: one strided FP32 matrix multiply with an epilogue, the building block of training on the NPU shader
 * core (training/README.md). Plain C: shared by the NIR kernel builder (gemm_kernels.h, needs Mesa) and the CPU
 * reference (mlp_ref.c, no Mesa).
 *
 * One kernel writes one output matrix C (M x N, row stride ldc):
 *   acc(m,n) = sum over k = 0..K-1, in that order, of A(m,k) * B(k,n), one fused multiply-add per term
 *   A(m,k) = A[m*a_ms + k*a_ks], B(k,n) = B[k*b_ks + n*b_ns]   (element strides: A.T or B.T is only other strides)
 * then the epilogue, in this order (flags):
 *   v = acc
 *   G_BIAS:     v = v + bias[n]
 *   G_SUB_AUX:  v = v - aux(m,n)
 *               v = v * alpha
 *   G_BETA:     v = fma(beta, C(m,n), v)        (C read before it is written: in-place updates)
 *   G_RELU:     v = max(v, 0)
 *   G_MASK_AUX: v = aux(m,n) > 0 ? v : 0
 *   store C(m,n) = v
 * aux(m,n) = aux[m*ldc + n]. G_A_ONES: A(m,k) = 1, acc = plain running sum of B over k (bias gradients), A unused.
 */
#ifndef GEMM_DESC_H
#define GEMM_DESC_H

enum gemm_flags {
   G_BIAS = 1u << 0,
   G_SUB_AUX = 1u << 1,
   G_BETA = 1u << 2,
   G_RELU = 1u << 3,
   G_MASK_AUX = 1u << 4,
   G_A_ONES = 1u << 5,
};

struct gemm_desc {
   const char *name;
   unsigned M, N, K;
   unsigned a_ms, a_ks; /* A(m,k) = A[m*a_ms + k*a_ks] */
   unsigned b_ks, b_ns; /* B(k,n) = B[k*b_ks + n*b_ns] */
   unsigned ldc;        /* C(m,n) = C[m*ldc + n], aux the same */
   unsigned flags;
   unsigned vn;         /* outputs per thread along n: 4 when N % 4 == 0 and ldc % 4 == 0, else 1 (gemm_desc_finish) */
};

/* Kernel input: 7 words. Addresses are 32-bit GPU virtual addresses; alpha and beta are float bits. */
enum { GEMM_ARG_C, GEMM_ARG_A, GEMM_ARG_B, GEMM_ARG_BIAS, GEMM_ARG_AUX, GEMM_ARG_ALPHA, GEMM_ARG_BETA, GEMM_ARGS };

/* K terms up to this many are emitted straight; larger K runs a loop of GEMM_UNROLL terms per iteration. */
#define GEMM_STRAIGHT_K 16
#define GEMM_UNROLL 4

static inline void
gemm_desc_finish(struct gemm_desc *d)
{
   d->vn = (d->N % 4 == 0 && d->ldc % 4 == 0) ? 4 : 1;
}

/* B(k, n..n+3) can be one 16-byte load */
static inline int
gemm_b_vec4(const struct gemm_desc *d)
{
   return d->vn == 4 && d->b_ns == 1 && (d->K == 1 || d->b_ks % 4 == 0);
}

/* Threads along x per workgroup: the largest power of two <= 64 that divides N / vn. */
static inline unsigned
gemm_block_x(const struct gemm_desc *d)
{
   unsigned nx = d->N / d->vn, bx = 64;
   while (bx > 1 && nx % bx)
      bx /= 2;
   return bx;
}

/* Highest element index + 1 each operand touches (0 = unused): the CPU-side bounds proof before any launch. */
static inline unsigned
gemm_extent_a(const struct gemm_desc *d)
{
   return (d->flags & G_A_ONES) ? 0 : (d->M - 1) * d->a_ms + (d->K - 1) * d->a_ks + 1;
}
static inline unsigned
gemm_extent_b(const struct gemm_desc *d)
{
   return (d->K - 1) * d->b_ks + (d->N - 1) * d->b_ns + 1;
}
static inline unsigned
gemm_extent_c(const struct gemm_desc *d)
{
   return (d->M - 1) * d->ldc + d->N;
}

#endif
