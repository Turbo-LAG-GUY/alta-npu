/* mlp_ref.h: CPU reference for training on the NPU shader core (training/README.md). No Mesa, no device.
 *
 * Network: in -> hid (ReLU) -> out, mean squared error, plain SGD, one minibatch of `batch` rows per step.
 * One SGD step = 7 kernels of gemm_desc.h, in launch order (mlp_descs):
 *   K_H   H  = relu(X @ W1 + b1)                    batch x hid
 *   K_D2  D2 = (2 / (batch*out)) * (H @ W2 + b2 - T)  batch x out    (dLoss/dY)
 *   K_D1  D1 = (D2 @ W2.T) * (H > 0)                  batch x hid    (dLoss/dZ1, uses W2 before its update)
 *   K_W2  W2 = W2 - lr * (H.T @ D2)
 *   K_B2  b2 = b2 - lr * colsum(D2)
 *   K_W1  W1 = W1 - lr * (X.T @ D1)
 *   K_B1  b1 = b1 - lr * colsum(D1)
 * gemm_ref() runs one kernel on the CPU with the kernel's own term order and epilogue (fused: fmaf per term, as
 * the kernel's ffma; unfused: a rounded product then a rounded add, to learn which one the hardware does).
 */
#ifndef MLP_REF_H
#define MLP_REF_H

#include <stddef.h>
#include <stdint.h>

#include "gemm_desc.h"

enum { K_H, K_D2, K_D1, K_W2, K_B2, K_W1, K_B1, MLP_KERNELS };

struct mlp_shape {
   unsigned in, hid, out, batch;
};

struct mlp_params {
   float *W1, *b1, *W2, *b2; /* W1: in x hid, W2: hid x out, row-major */
};

struct mlp_work {
   float *H, *D2, *D1;
};

struct mlp_data {
   unsigned n_train, n_test;
   float *Xtr, *Ttr, *Xte, *Tte; /* rows already shuffled once; batches are consecutive rows */
};

void gemm_ref(const struct gemm_desc *d, float *C, const float *A, const float *B, const float *bias,
              const float *aux, float alpha, float beta, int fused);

void mlp_descs(struct gemm_desc g[MLP_KERNELS], const struct mlp_shape *s);
float mlp_d2_alpha(const struct mlp_shape *s);

void mlp_params_alloc(const struct mlp_shape *s, struct mlp_params *p);
void mlp_params_copy(const struct mlp_shape *s, struct mlp_params *dst, const struct mlp_params *src);
void mlp_params_free(struct mlp_params *p);
void mlp_work_alloc(const struct mlp_shape *s, struct mlp_work *w);
void mlp_work_free(struct mlp_work *w);

/* teacher-student regression data: targets from a fixed random 32-wide ReLU teacher plus noise */
void mlp_make_data(const struct mlp_shape *s, unsigned n_train, unsigned n_test, uint64_t seed, struct mlp_data *d);
void mlp_init_params(const struct mlp_shape *s, uint64_t seed, struct mlp_params *p);

/* one SGD step of the float mirror on X (batch x in), T (batch x out) */
void mlp_step_ref(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], struct mlp_params *p,
                  struct mlp_work *w, const float *X, const float *T, float lr, int fused);

/* gradients of the batch loss with the float mirror's kernels (no update): gW1, gb1, gW2, gb2 */
void mlp_grads_ref(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], const struct mlp_params *p,
                   struct mlp_work *w, const float *X, const float *T, struct mlp_params *grad);

/* mean squared error over rows x out, forward in double from float parameters */
double mlp_loss(const struct mlp_shape *s, const struct mlp_params *p, const float *X, const float *T,
                unsigned rows);

/* finite-difference check of the double-precision backward pass on one batch: `dirs` random directions,
 * returns the largest relative error |fd - analytic| / max(|fd|, |analytic|, tiny); *float_rel gets the relative
 * norm error of the float mirror's gradients against the double ones (all four tensors together) */
double mlp_fd_check(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], const struct mlp_params *p,
                    const float *X, const float *T, unsigned dirs, uint64_t seed, double *float_rel);

/* batch order of an epoch: a permutation of 0..nb-1 from (seed, epoch) */
void mlp_batch_order(unsigned nb, uint64_t seed, unsigned epoch, unsigned *order);

/* comparison of two float tensors */
struct cmp {
   unsigned n, exact, ulp_max, nonfinite;
   double max_abs, ref_max, rel_norm, cosine;
};
struct cmp cmp_tensors(const float *got, const float *ref, size_t n);

double now_ms(void);

#endif
