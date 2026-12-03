/* mlp_ref.c: CPU reference for training on the NPU shader core; see mlp_ref.h. Built with -ffp-contract=off so
 * that only the explicit fmaf() calls are fused (the unfused variant must stay unfused). */
#include "mlp_ref.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------------------------------------------------------- one kernel, the kernel's own arithmetic */

void
gemm_ref(const struct gemm_desc *d, float *C, const float *A, const float *B, const float *bias, const float *aux,
         float alpha, float beta, int fused)
{
   float *acc = malloc(sizeof(float) * d->N);
   const int ones = !!(d->flags & G_A_ONES);

   for (unsigned m = 0; m < d->M; m++) {
      for (unsigned n = 0; n < d->N; n++)
         acc[n] = 0.0f;
      /* (m, k, n) order: per output the terms still come in k order, so this is the kernel's arithmetic, and the
       * inner loop runs along n (vectorizes when B's rows are contiguous) */
      for (unsigned k = 0; k < d->K; k++) {
         const float *brow = B + (size_t)k * d->b_ks;
         if (ones) {
            for (unsigned n = 0; n < d->N; n++)
               acc[n] = acc[n] + brow[(size_t)n * d->b_ns];
            continue;
         }
         const float a = A[(size_t)m * d->a_ms + (size_t)k * d->a_ks];
         if (fused) {
            if (d->b_ns == 1)
               for (unsigned n = 0; n < d->N; n++)
                  acc[n] = fmaf(a, brow[n], acc[n]);
            else
               for (unsigned n = 0; n < d->N; n++)
                  acc[n] = fmaf(a, brow[(size_t)n * d->b_ns], acc[n]);
         } else {
            for (unsigned n = 0; n < d->N; n++) {
               const float p = a * brow[(size_t)n * d->b_ns];
               acc[n] = acc[n] + p;
            }
         }
      }
      for (unsigned n = 0; n < d->N; n++) {
         const size_t ci = (size_t)m * d->ldc + n;
         float v = acc[n];
         if (d->flags & G_BIAS)
            v = v + bias[n];
         if (d->flags & G_SUB_AUX)
            v = v - aux[ci];
         v = v * alpha;
         if (d->flags & G_BETA)
            v = fmaf(beta, C[ci], v);
         if (d->flags & G_RELU)
            v = v > 0.0f ? v : 0.0f;
         if (d->flags & G_MASK_AUX)
            v = aux[ci] > 0.0f ? v : 0.0f;
         C[ci] = v;
      }
   }
   free(acc);
}

/* ---------------------------------------------------------------- the network */

void
mlp_descs(struct gemm_desc g[MLP_KERNELS], const struct mlp_shape *s)
{
   const unsigned in = s->in, hid = s->hid, out = s->out, B = s->batch;
   /*                             name  M    N    K    a_ms a_ks b_ks b_ns ldc  flags */
   g[K_H] = (struct gemm_desc){ "h", B, hid, in, in, 1, hid, 1, hid, G_BIAS | G_RELU, 0 };
   g[K_D2] = (struct gemm_desc){ "d2", B, out, hid, hid, 1, out, 1, out, G_BIAS | G_SUB_AUX, 0 };
   g[K_D1] = (struct gemm_desc){ "d1", B, hid, out, out, 1, 1, out, hid, G_MASK_AUX, 0 };
   g[K_W2] = (struct gemm_desc){ "w2", hid, out, B, 1, hid, out, 1, out, G_BETA, 0 };
   g[K_B2] = (struct gemm_desc){ "b2", 1, out, B, 0, 0, out, 1, out, G_BETA | G_A_ONES, 0 };
   g[K_W1] = (struct gemm_desc){ "w1", in, hid, B, 1, in, hid, 1, hid, G_BETA, 0 };
   g[K_B1] = (struct gemm_desc){ "b1", 1, hid, B, 0, 0, hid, 1, hid, G_BETA | G_A_ONES, 0 };
   for (unsigned i = 0; i < MLP_KERNELS; i++)
      gemm_desc_finish(&g[i]);
}

float
mlp_d2_alpha(const struct mlp_shape *s)
{
   return 2.0f / (float)(s->batch * s->out);
}

void
mlp_params_alloc(const struct mlp_shape *s, struct mlp_params *p)
{
   p->W1 = calloc((size_t)s->in * s->hid, sizeof(float));
   p->b1 = calloc(s->hid, sizeof(float));
   p->W2 = calloc((size_t)s->hid * s->out, sizeof(float));
   p->b2 = calloc(s->out, sizeof(float));
}

void
mlp_params_copy(const struct mlp_shape *s, struct mlp_params *dst, const struct mlp_params *src)
{
   memcpy(dst->W1, src->W1, sizeof(float) * s->in * s->hid);
   memcpy(dst->b1, src->b1, sizeof(float) * s->hid);
   memcpy(dst->W2, src->W2, sizeof(float) * s->hid * s->out);
   memcpy(dst->b2, src->b2, sizeof(float) * s->out);
}

void
mlp_params_free(struct mlp_params *p)
{
   free(p->W1);
   free(p->b1);
   free(p->W2);
   free(p->b2);
   memset(p, 0, sizeof(*p));
}

void
mlp_work_alloc(const struct mlp_shape *s, struct mlp_work *w)
{
   w->H = calloc((size_t)s->batch * s->hid, sizeof(float));
   w->D2 = calloc((size_t)s->batch * s->out, sizeof(float));
   w->D1 = calloc((size_t)s->batch * s->hid, sizeof(float));
}

void
mlp_work_free(struct mlp_work *w)
{
   free(w->H);
   free(w->D2);
   free(w->D1);
   memset(w, 0, sizeof(*w));
}

/* ---------------------------------------------------------------- random numbers (deterministic) */

static uint64_t
rng_next(uint64_t *s)
{
   uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
   z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
   z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
   return z ^ (z >> 31);
}

static double
rng_uniform(uint64_t *s)
{
   return ((rng_next(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double
rng_normal(uint64_t *s)
{
   const double u = rng_uniform(s), v = rng_uniform(s);
   return sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
}

void
mlp_batch_order(unsigned nb, uint64_t seed, unsigned epoch, unsigned *order)
{
   uint64_t st = seed * 0x100000001b3ull + epoch * 0x9e3779b9ull + 7;
   for (unsigned i = 0; i < nb; i++)
      order[i] = i;
   for (unsigned i = nb; i > 1; i--) {
      const unsigned j = (unsigned)(rng_next(&st) % i);
      const unsigned t = order[i - 1];
      order[i - 1] = order[j];
      order[j] = t;
   }
}

#define TEACHER_HID 32

void
mlp_make_data(const struct mlp_shape *s, unsigned n_train, unsigned n_test, uint64_t seed, struct mlp_data *d)
{
   uint64_t st = seed ^ 0xda7a5e7ull;
   const unsigned in = s->in, out = s->out, th = TEACHER_HID, n = n_train + n_test;
   double *tw1 = malloc(sizeof(double) * in * th), *tb1 = malloc(sizeof(double) * th);
   double *tw2 = malloc(sizeof(double) * th * out), *tb2 = malloc(sizeof(double) * out);
   for (unsigned i = 0; i < in * th; i++)
      tw1[i] = rng_normal(&st) / sqrt((double)in);
   for (unsigned i = 0; i < th; i++)
      tb1[i] = 0.1 * rng_normal(&st);
   for (unsigned i = 0; i < th * out; i++)
      tw2[i] = rng_normal(&st) * sqrt(2.0 / th);
   for (unsigned i = 0; i < out; i++)
      tb2[i] = 0.1 * rng_normal(&st);

   float *X = malloc(sizeof(float) * (size_t)n * in), *T = malloc(sizeof(float) * (size_t)n * out);
   double h[TEACHER_HID];
   for (unsigned r = 0; r < n; r++) {
      float *x = X + (size_t)r * in;
      for (unsigned i = 0; i < in; i++)
         x[i] = (float)rng_normal(&st);
      for (unsigned j = 0; j < th; j++) {
         double z = tb1[j];
         for (unsigned i = 0; i < in; i++)
            z += x[i] * tw1[(size_t)i * th + j];
         h[j] = z > 0 ? z : 0;
      }
      for (unsigned o = 0; o < out; o++) {
         double y = tb2[o];
         for (unsigned j = 0; j < th; j++)
            y += h[j] * tw2[(size_t)j * out + o];
         T[(size_t)r * out + o] = (float)(y + 0.05 * rng_normal(&st));
      }
   }
   d->n_train = n_train;
   d->n_test = n_test;
   d->Xtr = X;
   d->Ttr = T;
   d->Xte = X + (size_t)n_train * in;
   d->Tte = T + (size_t)n_train * out;
   free(tw1);
   free(tb1);
   free(tw2);
   free(tb2);
}

void
mlp_init_params(const struct mlp_shape *s, uint64_t seed, struct mlp_params *p)
{
   uint64_t st = seed ^ 0x1417ull;
   for (unsigned i = 0; i < s->in * s->hid; i++)
      p->W1[i] = (float)(rng_normal(&st) * sqrt(2.0 / s->in));
   for (unsigned i = 0; i < s->hid * s->out; i++)
      p->W2[i] = (float)(rng_normal(&st) * sqrt(1.0 / s->hid));
   memset(p->b1, 0, sizeof(float) * s->hid);
   memset(p->b2, 0, sizeof(float) * s->out);
}

/* ---------------------------------------------------------------- steps, gradients, loss */

void
mlp_step_ref(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], struct mlp_params *p,
             struct mlp_work *w, const float *X, const float *T, float lr, int fused)
{
   gemm_ref(&g[K_H], w->H, X, p->W1, p->b1, NULL, 1.0f, 0.0f, fused);
   gemm_ref(&g[K_D2], w->D2, w->H, p->W2, p->b2, T, mlp_d2_alpha(s), 0.0f, fused);
   gemm_ref(&g[K_D1], w->D1, w->D2, p->W2, NULL, w->H, 1.0f, 0.0f, fused);
   gemm_ref(&g[K_W2], p->W2, w->H, w->D2, NULL, NULL, -lr, 1.0f, fused);
   gemm_ref(&g[K_B2], p->b2, NULL, w->D2, NULL, NULL, -lr, 1.0f, fused);
   gemm_ref(&g[K_W1], p->W1, X, w->D1, NULL, NULL, -lr, 1.0f, fused);
   gemm_ref(&g[K_B1], p->b1, NULL, w->D1, NULL, NULL, -lr, 1.0f, fused);
}

void
mlp_grads_ref(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], const struct mlp_params *p,
              struct mlp_work *w, const float *X, const float *T, struct mlp_params *grad)
{
   struct gemm_desc gw[MLP_KERNELS];
   memcpy(gw, g, sizeof(gw));
   for (unsigned i = K_W2; i <= K_B1; i++)
      gw[i].flags &= ~G_BETA;
   gemm_ref(&g[K_H], w->H, X, p->W1, p->b1, NULL, 1.0f, 0.0f, 1);
   gemm_ref(&g[K_D2], w->D2, w->H, p->W2, p->b2, T, mlp_d2_alpha(s), 0.0f, 1);
   gemm_ref(&g[K_D1], w->D1, w->D2, p->W2, NULL, w->H, 1.0f, 0.0f, 1);
   gemm_ref(&gw[K_W2], grad->W2, w->H, w->D2, NULL, NULL, 1.0f, 0.0f, 1);
   gemm_ref(&gw[K_B2], grad->b2, NULL, w->D2, NULL, NULL, 1.0f, 0.0f, 1);
   gemm_ref(&gw[K_W1], grad->W1, X, w->D1, NULL, NULL, 1.0f, 0.0f, 1);
   gemm_ref(&gw[K_B1], grad->b1, NULL, w->D1, NULL, NULL, 1.0f, 0.0f, 1);
}

double
mlp_loss(const struct mlp_shape *s, const struct mlp_params *p, const float *X, const float *T, unsigned rows)
{
   double *h = malloc(sizeof(double) * s->hid), sum = 0;
   for (unsigned r = 0; r < rows; r++) {
      const float *x = X + (size_t)r * s->in;
      for (unsigned j = 0; j < s->hid; j++) {
         double z = p->b1[j];
         for (unsigned i = 0; i < s->in; i++)
            z += (double)x[i] * p->W1[(size_t)i * s->hid + j];
         h[j] = z > 0 ? z : 0;
      }
      for (unsigned o = 0; o < s->out; o++) {
         double y = p->b2[o];
         for (unsigned j = 0; j < s->hid; j++)
            y += h[j] * p->W2[(size_t)j * s->out + o];
         const double e = y - T[(size_t)r * s->out + o];
         sum += e * e;
      }
   }
   free(h);
   return sum / ((double)rows * s->out);
}

/* double-precision network on flat parameter vectors: [W1 | b1 | W2 | b2] */
static size_t
nparams(const struct mlp_shape *s)
{
   return (size_t)s->in * s->hid + s->hid + (size_t)s->hid * s->out + s->out;
}

static double
loss_d(const struct mlp_shape *s, const double *P, const float *X, const float *T, double *grad)
{
   const unsigned in = s->in, hid = s->hid, out = s->out, B = s->batch;
   const double *W1 = P, *b1 = W1 + (size_t)in * hid, *W2 = b1 + hid, *b2 = W2 + (size_t)hid * out;
   double *z = malloc(sizeof(double) * B * hid), *y = malloc(sizeof(double) * B * out), sum = 0;
   for (unsigned r = 0; r < B; r++) {
      for (unsigned j = 0; j < hid; j++) {
         double v = b1[j];
         for (unsigned i = 0; i < in; i++)
            v += (double)X[(size_t)r * in + i] * W1[(size_t)i * hid + j];
         z[(size_t)r * hid + j] = v;
      }
      for (unsigned o = 0; o < out; o++) {
         double v = b2[o];
         for (unsigned j = 0; j < hid; j++) {
            const double hv = z[(size_t)r * hid + j] > 0 ? z[(size_t)r * hid + j] : 0;
            v += hv * W2[(size_t)j * out + o];
         }
         y[(size_t)r * out + o] = v;
         const double e = v - T[(size_t)r * out + o];
         sum += e * e;
      }
   }
   const double L = sum / ((double)B * out);
   if (grad) {
      double *gW1 = grad, *gb1 = gW1 + (size_t)in * hid, *gW2 = gb1 + hid, *gb2 = gW2 + (size_t)hid * out;
      memset(grad, 0, sizeof(double) * nparams(s));
      double *dz = malloc(sizeof(double) * hid);
      for (unsigned r = 0; r < B; r++) {
         for (unsigned j = 0; j < hid; j++)
            dz[j] = 0;
         for (unsigned o = 0; o < out; o++) {
            const double dy = 2.0 * (y[(size_t)r * out + o] - T[(size_t)r * out + o]) / ((double)B * out);
            gb2[o] += dy;
            for (unsigned j = 0; j < hid; j++) {
               const double zz = z[(size_t)r * hid + j];
               gW2[(size_t)j * out + o] += (zz > 0 ? zz : 0) * dy;
               dz[j] += W2[(size_t)j * out + o] * dy;
            }
         }
         for (unsigned j = 0; j < hid; j++) {
            const double d = z[(size_t)r * hid + j] > 0 ? dz[j] : 0;
            gb1[j] += d;
            for (unsigned i = 0; i < in; i++)
               gW1[(size_t)i * hid + j] += (double)X[(size_t)r * in + i] * d;
         }
      }
      free(dz);
   }
   free(z);
   free(y);
   return L;
}

double
mlp_fd_check(const struct mlp_shape *s, const struct gemm_desc g[MLP_KERNELS], const struct mlp_params *p,
             const float *X, const float *T, unsigned dirs, uint64_t seed, double *float_rel)
{
   const size_t np = nparams(s);
   double *P = malloc(sizeof(double) * np), *G = malloc(sizeof(double) * np);
   double *Pp = malloc(sizeof(double) * np), *D = malloc(sizeof(double) * np);
   size_t o = 0;
   for (size_t i = 0; i < (size_t)s->in * s->hid; i++)
      P[o++] = p->W1[i];
   for (size_t i = 0; i < s->hid; i++)
      P[o++] = p->b1[i];
   for (size_t i = 0; i < (size_t)s->hid * s->out; i++)
      P[o++] = p->W2[i];
   for (size_t i = 0; i < s->out; i++)
      P[o++] = p->b2[i];
   loss_d(s, P, X, T, G);

   uint64_t st = seed ^ 0xfdull;
   const double eps = 1e-5;
   double worst = 0;
   for (unsigned r = 0; r < dirs; r++) {
      double dot = 0;
      for (size_t i = 0; i < np; i++) {
         D[i] = rng_normal(&st);
         dot += D[i] * G[i];
      }
      for (size_t i = 0; i < np; i++)
         Pp[i] = P[i] + eps * D[i];
      const double lp = loss_d(s, Pp, X, T, NULL);
      for (size_t i = 0; i < np; i++)
         Pp[i] = P[i] - eps * D[i];
      const double lm = loss_d(s, Pp, X, T, NULL);
      const double fd = (lp - lm) / (2 * eps);
      const double scale = fmax(fmax(fabs(fd), fabs(dot)), 1e-12);
      const double e = fabs(fd - dot) / scale;
      if (e > worst)
         worst = e;
   }

   /* float mirror gradients against the double ones */
   struct mlp_params gf;
   struct mlp_work w;
   mlp_params_alloc(s, &gf);
   mlp_work_alloc(s, &w);
   mlp_grads_ref(s, g, p, &w, X, T, &gf);
   double num = 0, den = 0;
   o = 0;
   const float *parts[4] = { gf.W1, gf.b1, gf.W2, gf.b2 };
   const size_t lens[4] = { (size_t)s->in * s->hid, s->hid, (size_t)s->hid * s->out, s->out };
   for (unsigned t = 0; t < 4; t++)
      for (size_t i = 0; i < lens[t]; i++, o++) {
         const double e = parts[t][i] - G[o];
         num += e * e;
         den += G[o] * G[o];
      }
   *float_rel = sqrt(num / (den > 0 ? den : 1));
   mlp_params_free(&gf);
   mlp_work_free(&w);
   free(P);
   free(G);
   free(Pp);
   free(D);
   return worst;
}

/* ---------------------------------------------------------------- comparison */

static int64_t
ordered(float f)
{
   int32_t i;
   memcpy(&i, &f, 4);
   if (f == 0.0f)
      return 0; /* -0 == +0 */
   return i < 0 ? -(int64_t)(i & 0x7fffffff) : (int64_t)i;
}

struct cmp
cmp_tensors(const float *got, const float *ref, size_t n)
{
   struct cmp c = { .n = (unsigned)n };
   double num = 0, den = 0, gg = 0, dot = 0;
   for (size_t i = 0; i < n; i++) {
      if (!isfinite(got[i]) || !isfinite(ref[i])) {
         c.nonfinite++;
         continue;
      }
      const double d = (double)got[i] - ref[i];
      if (got[i] == ref[i])
         c.exact++;
      const int64_t u = llabs(ordered(got[i]) - ordered(ref[i]));
      if (u > c.ulp_max)
         c.ulp_max = u > 0xffffffffll ? 0xffffffffu : (unsigned)u;
      if (fabs(d) > c.max_abs)
         c.max_abs = fabs(d);
      if (fabs(ref[i]) > c.ref_max)
         c.ref_max = fabs(ref[i]);
      num += d * d;
      den += (double)ref[i] * ref[i];
      gg += (double)got[i] * got[i];
      dot += (double)got[i] * ref[i];
   }
   c.rel_norm = den > 0 ? sqrt(num / den) : sqrt(num);
   c.cosine = (den > 0 && gg > 0) ? dot / sqrt(den * gg) : (num == 0 ? 1.0 : 0.0);
   return c;
}

double
now_ms(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
