/*
 * mlp_train: training a small network on the A311D NPU's shader core (training/README.md), 2026-12-03.
 * Forward, backward and the SGD update all run as the 7 strided FP32 matrix-multiply kernels of gemm_desc.h,
 * compiled by the etnaviv compute port (~/Documents/AI_Projects/mesa-compute) and launched with its launch_grid.
 * Every result is checked against the CPU mirror of mlp_ref.c (the same terms in the same order).
 *
 * usage:
 *   mlp_train --cpu-only [opts]   no device: finite-difference check of the backward pass, float vs double
 *                                 gradients, a CPU training run
 *   mlp_train --offline [opts]    fake NPU (LD_PRELOAD=~/Documents/AI_Projects/npu-shader/shim/libnpu_etna_shim.so):
 *                                 compiles the kernels and builds and "submits" every grid; nothing executes
 *   mlp_train [opts]              the NPU: ONLY through ~/alta-npu/scripts/npu-attempt, with Jordan's OK
 * options:
 *   --single NAME     launch only kernel NAME (h d2 d1 w2 b2 w1 b1) once on step-0 inputs, compare, stop
 *   --check N         lockstep steps (default 3): each starts from the device's own weights; every tensor of the
 *                     step is compared with the CPU mirror
 *   --steps S         free-running steps after the checks (default 0), from the initial weights, device and CPU
 *                     mirror side by side with the same batches
 *   --per-submit P    steps per submit in the free run (default 8)
 *   --log L           read the device weights and log losses every L steps (a multiple of P, default 64)
 *   --lr X --seed N   learning rate (0.05), seed of data, init and batch order (1)
 *   --in N --hid N --out N --batch N   network shape (128 64 8 32)
 *   --train N --test N                 dataset rows (4096 1024)
 *   --mirror fused|unfused   the CPU mirror's multiply-add (default fused = fmaf per term). The shader core's
 *                     `mad` rounds the product (TRN-LADDER 2026-12-03), so `unfused` should match it bit for bit;
 *                     the free run then compares all weights bitwise after every submit
 *   --cpu N           pin the process to CPU N first (2-5 = the A73s, 0-1 = the A53s)
 *   --bench NAME|all  time kernel NAME (or each kernel): 1 launch and --reps R launches (48) in one submit, 5
 *                     rounds, medians; per launch = (T(R) - T(1)) / (R - 1). In-place kernels keep updating the
 *                     weights, so nothing is compared, only the canary and that every tensor stays finite
 * ETNA_MESA_DEBUG=shaderdb prints each kernel's instructions and temps when it is compiled.
 * Exit: 0 PASS (or OFFLINE / CPU-only success), 3 MISMATCH, 4 fence TIMEOUT, 2 setup error.
 */
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"
#include "etnaviv/drm/etnaviv_drm_public.h"

#include "gemm_kernels.h"
#include "mlp_ref.h"

#define CANARY_BYTES 4096
#define CANARY_WORD 0xdeadbeefu
#define FENCE_NS 3000000000ull

static const char *const kname[MLP_KERNELS] = { "h", "d2", "d1", "w2", "b2", "w1", "b1" };

/* ---------------------------------------------------------------- options */

struct opts {
   bool cpu_only, offline;
   bool fused; /* the CPU mirror's arithmetic: fmaf per term (true) or product, then add (false) */
   int cpu;    /* pin to this CPU, -1 = no pinning */
   const char *single, *bench;
   unsigned check, steps, per_submit, log, reps;
   float lr;
   uint64_t seed;
   struct mlp_shape s;
   unsigned n_train, n_test;
};

static int
parse(int argc, char **argv, struct opts *o)
{
   *o = (struct opts){ .fused = true, .cpu = -1, .check = 3, .per_submit = 8, .log = 64, .reps = 48, .lr = 0.05f,
                       .seed = 1, .s = { 128, 64, 8, 32 }, .n_train = 4096, .n_test = 1024 };
   for (int i = 1; i < argc; i++) {
      const char *a = argv[i];
      const bool v = i + 1 < argc;
      if (!strcmp(a, "--cpu-only"))
         o->cpu_only = true;
      else if (!strcmp(a, "--offline"))
         o->offline = true;
      else if (!strcmp(a, "--single") && v)
         o->single = argv[++i];
      else if (!strcmp(a, "--check") && v)
         o->check = atoi(argv[++i]);
      else if (!strcmp(a, "--steps") && v)
         o->steps = atoi(argv[++i]);
      else if (!strcmp(a, "--per-submit") && v)
         o->per_submit = atoi(argv[++i]);
      else if (!strcmp(a, "--log") && v)
         o->log = atoi(argv[++i]);
      else if (!strcmp(a, "--lr") && v)
         o->lr = atof(argv[++i]);
      else if (!strcmp(a, "--seed") && v)
         o->seed = strtoull(argv[++i], NULL, 0);
      else if (!strcmp(a, "--in") && v)
         o->s.in = atoi(argv[++i]);
      else if (!strcmp(a, "--hid") && v)
         o->s.hid = atoi(argv[++i]);
      else if (!strcmp(a, "--out") && v)
         o->s.out = atoi(argv[++i]);
      else if (!strcmp(a, "--batch") && v)
         o->s.batch = atoi(argv[++i]);
      else if (!strcmp(a, "--train") && v)
         o->n_train = atoi(argv[++i]);
      else if (!strcmp(a, "--test") && v)
         o->n_test = atoi(argv[++i]);
      else if (!strcmp(a, "--mirror") && v && (!strcmp(argv[i + 1], "fused") || !strcmp(argv[i + 1], "unfused")))
         o->fused = !strcmp(argv[++i], "fused");
      else if (!strcmp(a, "--cpu") && v)
         o->cpu = atoi(argv[++i]);
      else if (!strcmp(a, "--bench") && v)
         o->bench = argv[++i];
      else if (!strcmp(a, "--reps") && v)
         o->reps = atoi(argv[++i]);
      else {
         fprintf(stderr, "unknown or incomplete option %s (see the comment at the top of mlp_train.c)\n", a);
         return -1;
      }
   }
   const struct mlp_shape *s = &o->s;
   if (!s->in || !s->hid || !s->out || !s->batch || s->batch > o->n_train || o->n_train % s->batch ||
       !o->per_submit || !o->log || o->log % o->per_submit || o->steps % o->per_submit) {
      fprintf(stderr, "bad sizes: need batch | train rows, per-submit | log, per-submit | steps\n");
      return -1;
   }
   if (o->reps < 2 || o->reps > 256 || o->cpu < -1 || o->cpu > 5) {
      fprintf(stderr, "bad --reps (2..256) or --cpu (0..5)\n");
      return -1;
   }
   return 0;
}

/* ---------------------------------------------------------------- printing */

static void
print_cmp(const char *phase, unsigned step, const char *what, const struct cmp *c)
{
   printf("{\"phase\": \"%s\", \"step\": %u, \"tensor\": \"%s\", \"n\": %u, \"exact\": %u, \"ulp_max\": %u, "
          "\"max_abs\": %.3g, \"ref_max\": %.3g, \"rel_norm\": %.3g, \"cosine\": %.9f, \"nonfinite\": %u}\n",
          phase, step, what, c->n, c->exact, c->ulp_max, c->max_abs, c->ref_max, c->rel_norm, c->cosine,
          c->nonfinite);
}

static int
cmp_double(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return x < y ? -1 : x > y;
}

static double
median(double *v, unsigned n)
{
   if (!n)
      return 0;
   qsort(v, n, sizeof(double), cmp_double);
   return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ---------------------------------------------------------------- CPU-only mode */

static int
run_cpu_only(const struct opts *o, const struct mlp_data *data, const struct mlp_params *init)
{
   const struct mlp_shape *s = &o->s;
   struct gemm_desc g[MLP_KERNELS];
   mlp_descs(g, s);

   double float_rel = 0;
   const double fd = mlp_fd_check(s, g, init, data->Xtr, data->Ttr, 16, o->seed, &float_rel);
   const bool grads_ok = fd < 1e-5 && float_rel < 1e-5;
   printf("{\"phase\": \"gradcheck\", \"fd_worst_rel\": %.3g, \"float_vs_double_rel\": %.3g, \"result\": \"%s\"}\n",
          fd, float_rel, grads_ok ? "PASS" : "FAIL");

   struct mlp_params p;
   struct mlp_work w;
   mlp_params_alloc(s, &p);
   mlp_params_copy(s, &p, init);
   mlp_work_alloc(s, &w);
   const unsigned nb = o->n_train / s->batch, train_rows = o->n_train < 1024 ? o->n_train : 1024;
   unsigned *order = malloc(sizeof(unsigned) * nb);
   const double test0 = mlp_loss(s, &p, data->Xte, data->Tte, o->n_test);
   printf("{\"phase\": \"cpu-train\", \"step\": 0, \"train_loss\": %.6f, \"test_loss\": %.6f}\n",
          mlp_loss(s, &p, data->Xtr, data->Ttr, train_rows), test0);
   double ms = 0, test = test0;
   for (unsigned st = 0; st < o->steps; st++) {
      if (st % nb == 0)
         mlp_batch_order(nb, o->seed, st / nb, order);
      const unsigned bi = order[st % nb];
      const double t0 = now_ms();
      mlp_step_ref(s, g, &p, &w, data->Xtr + (size_t)bi * s->batch * s->in,
                   data->Ttr + (size_t)bi * s->batch * s->out, o->lr, o->fused);
      ms += now_ms() - t0;
      if ((st + 1) % o->log == 0 || st + 1 == o->steps) {
         test = mlp_loss(s, &p, data->Xte, data->Tte, o->n_test);
         printf("{\"phase\": \"cpu-train\", \"step\": %u, \"train_loss\": %.6f, \"test_loss\": %.6f}\n", st + 1,
                mlp_loss(s, &p, data->Xtr, data->Ttr, train_rows), test);
      }
   }
   printf("{\"result\": \"%s\", \"mode\": \"cpu-only\", \"mirror\": \"%s\", \"steps\": %u, \"test_loss_start\": %.6f, "
          "\"test_loss_end\": %.6f, \"cpu_mirror_ms_per_step\": %.4f}\n",
          grads_ok ? "PASS" : "FAIL", o->fused ? "fused" : "unfused", o->steps, test0, test,
          o->steps ? ms / o->steps : 0.0);
   free(order);
   mlp_params_free(&p);
   mlp_work_free(&w);
   return grads_ok ? 0 : 3;
}

/* ---------------------------------------------------------------- device */

static bool
is_etnaviv(int fd)
{
   drmVersionPtr v = drmGetVersion(fd);
   const bool etna = v && !strcmp(v->name, "etnaviv");
   drmFreeVersion(v);
   return etna;
}

static int
open_etnaviv(bool offline)
{
   /* the shim exports this symbol; its presence decides which kind of node may be opened (as cs_run) */
   const bool shim = dlsym(RTLD_DEFAULT, "npu_etna_shim_active") != NULL;
   if (offline != shim) {
      fprintf(stderr, offline ? "--offline needs LD_PRELOAD=.../npu-shader/shim/libnpu_etna_shim.so; nothing opened\n"
                              : "the NPU shim is loaded: use --offline (or unset LD_PRELOAD); nothing opened\n");
      return -1;
   }
   if (offline) {
      const int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
      if (fd >= 0 && is_etnaviv(fd)) {
         printf("offline: fake NPU (shim), submits are recorded, not executed\n");
         return fd;
      }
      if (fd >= 0)
         close(fd);
      return -1;
   }
   for (int minor = 128; minor < 192; minor++) {
      char path[64];
      snprintf(path, sizeof(path), "/dev/dri/renderD%d", minor);
      const int fd = open(path, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      if (is_etnaviv(fd)) {
         printf("%s: etnaviv\n", path);
         return fd;
      }
      close(fd);
   }
   return -1;
}

static void
debug_message(void *data, unsigned *id, enum util_debug_type type, const char *fmt, va_list args)
{
   printf("driver: ");
   vprintf(fmt, args);
   printf("\n");
}

/* byte offsets in the one device buffer (the arena); every region 256-byte aligned */
struct layout {
   size_t xtr, ttr, w1, b1, w2, b2, h, d2, d1, end, total;
};

static size_t
al(size_t x)
{
   return (x + 255) & ~(size_t)255;
}

static struct layout
make_layout(const struct mlp_shape *s, unsigned n_train)
{
   struct layout l;
   size_t o = 0;
   l.xtr = o, o = al(o + sizeof(float) * n_train * s->in);
   l.ttr = o, o = al(o + sizeof(float) * n_train * s->out);
   l.w1 = o, o = al(o + sizeof(float) * s->in * s->hid);
   l.b1 = o, o = al(o + sizeof(float) * s->hid);
   l.w2 = o, o = al(o + sizeof(float) * s->hid * s->out);
   l.b2 = o, o = al(o + sizeof(float) * s->out);
   l.h = o, o = al(o + sizeof(float) * s->batch * s->hid);
   l.d2 = o, o = al(o + sizeof(float) * s->batch * s->out);
   l.d1 = o, o = al(o + sizeof(float) * s->batch * s->hid);
   l.end = o;
   l.total = o + CANARY_BYTES;
   return l;
}

/* kernel operands as arena byte offsets */
struct gargs {
   size_t c, a, b, bias, aux;
   float alpha, beta;
};

static struct gargs
step_args(const struct mlp_shape *s, const struct layout *l, unsigned k, unsigned bi, float lr)
{
   const size_t x = l->xtr + sizeof(float) * (size_t)bi * s->batch * s->in;
   const size_t t = l->ttr + sizeof(float) * (size_t)bi * s->batch * s->out;
   switch (k) {
   case K_H: return (struct gargs){ l->h, x, l->w1, l->b1, 0, 1.0f, 0.0f };
   case K_D2: return (struct gargs){ l->d2, l->h, l->w2, l->b2, t, mlp_d2_alpha(s), 0.0f };
   case K_D1: return (struct gargs){ l->d1, l->d2, l->w2, 0, l->h, 1.0f, 0.0f };
   case K_W2: return (struct gargs){ l->w2, l->h, l->d2, 0, 0, -lr, 1.0f };
   case K_B2: return (struct gargs){ l->b2, 0, l->d2, 0, 0, -lr, 1.0f };
   case K_W1: return (struct gargs){ l->w1, x, l->d1, 0, 0, -lr, 1.0f };
   default: return (struct gargs){ l->b1, 0, l->d1, 0, 0, -lr, 1.0f };
   }
}

/* the CPU-side bounds and alignment proof for one launch: everything the kernel can touch lies inside the data
 * region (never the canary), and every 16-byte access is 16-byte aligned */
static bool
args_ok(const struct gemm_desc *d, const struct gargs *g, size_t end, char *why, size_t why_len)
{
   const bool v4 = d->vn == 4;
   struct {
      const char *name;
      bool used;
      size_t off, extent;
      bool vec4;
   } ops[] = {
      { "C", true, g->c, gemm_extent_c(d), v4 },
      { "A", !(d->flags & G_A_ONES), g->a, gemm_extent_a(d), false },
      { "B", true, g->b, gemm_extent_b(d), gemm_b_vec4(d) },
      { "bias", !!(d->flags & G_BIAS), g->bias, d->N, v4 },
      { "aux", !!(d->flags & (G_SUB_AUX | G_MASK_AUX)), g->aux, gemm_extent_c(d), v4 },
   };
   for (unsigned i = 0; i < sizeof(ops) / sizeof(ops[0]); i++) {
      if (!ops[i].used)
         continue;
      if (ops[i].off + sizeof(float) * ops[i].extent > end || ops[i].off % 4 || (ops[i].vec4 && ops[i].off % 16)) {
         snprintf(why, why_len, "kernel %s operand %s: offset %zu extent %zu floats, data end %zu", d->name,
                  ops[i].name, ops[i].off, ops[i].extent, end);
         return false;
      }
   }
   return true;
}

struct dev {
   bool offline;
   int fd;
   struct pipe_screen *ps;
   struct pipe_context *pc;
   void *cso[MLP_KERNELS];
   struct pipe_resource *arena;
   uint32_t base;
   struct layout l;
   struct gemm_desc g[MLP_KERNELS];
   unsigned launches;
};

static void
launch(struct dev *dv, unsigned k, const struct gargs *ga)
{
   const struct gemm_desc *d = &dv->g[k];
   const uint32_t unused = dv->base; /* operands a kernel does not read still get a valid address */
   float alpha = ga->alpha, beta = ga->beta;
   uint32_t args[GEMM_ARGS];
   args[GEMM_ARG_C] = dv->base + (uint32_t)ga->c;
   args[GEMM_ARG_A] = (d->flags & G_A_ONES) ? unused : dv->base + (uint32_t)ga->a;
   args[GEMM_ARG_B] = dv->base + (uint32_t)ga->b;
   args[GEMM_ARG_BIAS] = (d->flags & G_BIAS) ? dv->base + (uint32_t)ga->bias : unused;
   args[GEMM_ARG_AUX] = (d->flags & (G_SUB_AUX | G_MASK_AUX)) ? dv->base + (uint32_t)ga->aux : unused;
   memcpy(&args[GEMM_ARG_ALPHA], &alpha, 4);
   memcpy(&args[GEMM_ARG_BETA], &beta, 4);

   const unsigned bx = gemm_block_x(d);
   struct pipe_grid_info gi = { .work_dim = 2, .block = { bx, 1, 1 }, .grid = { d->N / d->vn / bx, d->M, 1 } };
   dv->pc->bind_compute_state(dv->pc, dv->cso[k]);
   dv->pc->set_constant_buffer(dv->pc, MESA_SHADER_COMPUTE, 0,
                               &(struct pipe_constant_buffer){ .user_buffer = args, .buffer_size = sizeof(args) });
   dv->pc->launch_grid(dv->pc, &gi); /* reads args now: they are emitted into the command stream */
   dv->launches++;
}

/* flush the queued grids and wait for them; false on a fence timeout */
static bool
finish(struct dev *dv)
{
   struct pipe_fence_handle *fence = NULL;
   dv->pc->flush(dv->pc, &fence, 0);
   const bool done = fence && dv->ps->fence_finish(dv->ps, NULL, fence, FENCE_NS);
   dv->ps->fence_reference(dv->ps, &fence, NULL);
   return done;
}

static void
dev_read(struct dev *dv, size_t off, void *dst, size_t bytes)
{
   pipe_buffer_read(dv->pc, dv->arena, off, bytes, dst);
}

static void
dev_write(struct dev *dv, size_t off, const void *src, size_t bytes)
{
   pipe_buffer_write(dv->pc, dv->arena, off, bytes, src);
}

/* fill n floats at off with a quiet NaN */
static void
poison(struct dev *dv, size_t off, size_t n)
{
   float *nan = malloc(sizeof(float) * n);
   const uint32_t q = 0x7fc00000u;
   for (size_t i = 0; i < n; i++)
      memcpy(&nan[i], &q, 4);
   dev_write(dv, off, nan, sizeof(float) * n);
   free(nan);
}

static void
read_params(struct dev *dv, const struct mlp_shape *s, struct mlp_params *p)
{
   dev_read(dv, dv->l.w1, p->W1, sizeof(float) * s->in * s->hid);
   dev_read(dv, dv->l.b1, p->b1, sizeof(float) * s->hid);
   dev_read(dv, dv->l.w2, p->W2, sizeof(float) * s->hid * s->out);
   dev_read(dv, dv->l.b2, p->b2, sizeof(float) * s->out);
}

static void
write_params(struct dev *dv, const struct mlp_shape *s, const struct mlp_params *p)
{
   dev_write(dv, dv->l.w1, p->W1, sizeof(float) * s->in * s->hid);
   dev_write(dv, dv->l.b1, p->b1, sizeof(float) * s->hid);
   dev_write(dv, dv->l.w2, p->W2, sizeof(float) * s->hid * s->out);
   dev_write(dv, dv->l.b2, p->b2, sizeof(float) * s->out);
}

static int
dev_open(struct dev *dv, const struct opts *o, const struct mlp_data *data)
{
   const struct mlp_shape *s = &o->s;
   dv->offline = o->offline;
   mlp_descs(dv->g, s);
   dv->l = make_layout(s, o->n_train);

   /* prove every launch of the run in bounds before anything opens the device */
   const unsigned nb = o->n_train / s->batch;
   char why[256];
   for (unsigned bi = 0; bi < nb; bi++)
      for (unsigned k = 0; k < MLP_KERNELS; k++) {
         const struct gargs ga = step_args(s, &dv->l, k, bi, o->lr);
         if (!args_ok(&dv->g[k], &ga, dv->l.end, why, sizeof(why))) {
            fprintf(stderr, "bounds proof failed: %s\n", why);
            return -1;
         }
      }
   if (dv->l.total > 64u << 20) {
      fprintf(stderr, "arena of %zu bytes is too big for this test\n", dv->l.total);
      return -1;
   }

   dv->fd = open_etnaviv(o->offline);
   if (dv->fd < 0) {
      fprintf(stderr, "no etnaviv render node\n");
      return -1;
   }
   dv->ps = etna_drm_screen_create(dv->fd);
   dv->pc = dv->ps ? dv->ps->context_create(dv->ps, NULL, PIPE_CONTEXT_COMPUTE_ONLY) : NULL;
   if (!dv->pc || !dv->pc->launch_grid) {
      fprintf(stderr, "no compute context\n");
      return -1;
   }
   struct util_debug_callback cb = { .async = false, .debug_message = debug_message };
   dv->pc->set_debug_callback(dv->pc, &cb);

   for (unsigned k = 0; k < MLP_KERNELS; k++) {
      const struct gemm_desc *d = &dv->g[k];
      printf("kernel %s: M %u N %u K %u, vn %u, B %s, block %u, grid %u x %u, %s\n", d->name, d->M, d->N, d->K,
             d->vn, gemm_b_vec4(d) ? "vec4" : "scalar", gemm_block_x(d), d->N / d->vn / gemm_block_x(d), d->M,
             d->K <= GEMM_STRAIGHT_K ? "straight" : "loop");
      nir_shader *nir = gemm_build(dv->ps->nir_options[MESA_SHADER_COMPUTE], d);
      struct pipe_compute_state cs = { .ir_type = PIPE_SHADER_IR_NIR, .prog = nir };
      dv->cso[k] = dv->pc->create_compute_state(dv->pc, &cs);
      if (!dv->cso[k]) {
         fprintf(stderr, "kernel %s: create_compute_state failed\n", d->name);
         return -1;
      }
   }

   dv->arena = pipe_buffer_create(dv->ps, PIPE_BIND_GLOBAL, PIPE_USAGE_DEFAULT, dv->l.total);
   if (!dv->arena) {
      fprintf(stderr, "arena allocation failed\n");
      return -1;
   }
   uint8_t *img = calloc(1, dv->l.total);
   memcpy(img + dv->l.xtr, data->Xtr, sizeof(float) * o->n_train * s->in);
   memcpy(img + dv->l.ttr, data->Ttr, sizeof(float) * o->n_train * s->out);
   for (size_t i = dv->l.end; i < dv->l.total; i += 4)
      *(uint32_t *)(img + i) = CANARY_WORD;
   dev_write(dv, 0, img, dv->l.total);
   free(img);

   struct pipe_resource *res[1] = { dv->arena };
   uint32_t addr = 0; /* in: offset into the buffer, out: its GPU address */
   uint32_t *handles[1] = { &addr };
   dv->pc->set_global_binding(dv->pc, 0, 1, res, handles);
   dv->base = addr;
   printf("arena: %zu bytes (data %zu + canary %u) at GPU address 0x%08x\n", dv->l.total, dv->l.end, CANARY_BYTES,
          dv->base);
   return 0;
}

static unsigned
canary_damage(struct dev *dv)
{
   uint32_t *c = malloc(CANARY_BYTES);
   dev_read(dv, dv->l.end, c, CANARY_BYTES);
   unsigned bad = 0;
   for (unsigned i = 0; i < CANARY_BYTES / 4; i++)
      bad += c[i] != CANARY_WORD;
   free(c);
   return bad;
}

static void
dev_close(struct dev *dv)
{
   if (dv->pc) {
      dv->pc->set_global_binding(dv->pc, 0, 1, NULL, NULL);
      for (unsigned k = 0; k < MLP_KERNELS; k++)
         if (dv->cso[k])
            dv->pc->delete_compute_state(dv->pc, dv->cso[k]);
   }
   pipe_resource_reference(&dv->arena, NULL);
   if (dv->pc)
      dv->pc->destroy(dv->pc);
   if (dv->ps)
      dv->ps->destroy(dv->ps);
}

/* tolerances: per-step tensors against the CPU mirror, and the updates (new - old weights) */
#define TOL_REL 1e-5
#define TOL_DELTA_REL 1e-4

static bool
judge(const struct cmp *c, double tol)
{
   return !c->nonfinite && c->rel_norm <= tol;
}

/* --single NAME: one kernel, step-0 inputs computed on the CPU and written to the arena first */
static int
run_single(struct dev *dv, const struct opts *o, const struct mlp_data *data, const struct mlp_params *init,
           unsigned k)
{
   const struct mlp_shape *s = &o->s;
   struct mlp_work w;
   struct mlp_params p;
   mlp_work_alloc(s, &w);
   mlp_params_alloc(s, &p);
   mlp_params_copy(s, &p, init);
   const unsigned bi = 0; /* the first batch of the arena */
   const float *X = data->Xtr, *T = data->Ttr;
   /* step-0 activations on the CPU, so every kernel sees realistic inputs */
   gemm_ref(&dv->g[K_H], w.H, X, p.W1, p.b1, NULL, 1.0f, 0.0f, o->fused);
   gemm_ref(&dv->g[K_D2], w.D2, w.H, p.W2, p.b2, T, mlp_d2_alpha(s), 0.0f, o->fused);
   gemm_ref(&dv->g[K_D1], w.D1, w.D2, p.W2, NULL, w.H, 1.0f, 0.0f, o->fused);
   write_params(dv, s, &p);
   dev_write(dv, dv->l.h, w.H, sizeof(float) * s->batch * s->hid);
   dev_write(dv, dv->l.d2, w.D2, sizeof(float) * s->batch * s->out);
   dev_write(dv, dv->l.d1, w.D1, sizeof(float) * s->batch * s->hid);

   const struct gargs ga = step_args(s, &dv->l, k, bi, o->lr);
   const struct gemm_desc *d = &dv->g[k];
   const size_t cn = gemm_extent_c(d);
   float *ref = malloc(sizeof(float) * cn), *got = malloc(sizeof(float) * cn);
   /* the CPU result from the same inputs (C's old contents matter for the in-place updates) */
   const float *Ain = NULL, *Bin = NULL, *bias = NULL, *aux = NULL;
   switch (k) {
   case K_H: Ain = X, Bin = p.W1, bias = p.b1; break;
   case K_D2: Ain = w.H, Bin = p.W2, bias = p.b2, aux = T; break;
   case K_D1: Ain = w.D2, Bin = p.W2, aux = w.H; break;
   case K_W2: Ain = w.H, Bin = w.D2; memcpy(ref, p.W2, sizeof(float) * cn); break;
   case K_B2: Bin = w.D2; memcpy(ref, p.b2, sizeof(float) * cn); break;
   case K_W1: Ain = X, Bin = w.D1; memcpy(ref, p.W1, sizeof(float) * cn); break;
   default: Bin = w.D1; memcpy(ref, p.b1, sizeof(float) * cn); break;
   }
   const bool in_place = d->flags & G_BETA;
   float *old = malloc(sizeof(float) * cn);
   memcpy(old, ref, sizeof(float) * cn); /* in-place kernels: C's contents before the update */
   gemm_ref(d, ref, Ain, Bin, bias, aux, ga.alpha, ga.beta, o->fused);
   if (!in_place)
      poison(dv, ga.c, cn); /* an output the kernel never writes reads back as NaN */

   const double t0 = now_ms();
   launch(dv, k, &ga);
   const bool done = finish(dv);
   const double ms = now_ms() - t0;
   if (!done) {
      printf("{\"result\": \"TIMEOUT\", \"kernel\": \"%s\"}\n", d->name);
      return 4;
   }
   dev_read(dv, ga.c, got, sizeof(float) * cn);
   const struct cmp c = cmp_tensors(got, ref, cn);
   print_cmp("single", 0, d->name, &c);
   bool ok = judge(&c, TOL_REL);
   if (in_place) {
      /* the update itself (new - old), so a kernel that wrote nothing can't pass on the old values */
      for (size_t j = 0; j < cn; j++) {
         got[j] -= old[j];
         ref[j] -= old[j];
      }
      const struct cmp cd = cmp_tensors(got, ref, cn);
      print_cmp("single", 0, "delta", &cd);
      ok &= judge(&cd, TOL_DELTA_REL);
   }
   free(old);
   const unsigned bad = canary_damage(dv);
   ok &= !bad;
   printf("{\"result\": \"%s\", \"mode\": \"single\", \"kernel\": \"%s\", \"launch_ms\": %.3f, "
          "\"canary_damaged_words\": %u}\n",
          dv->offline ? "OFFLINE" : ok ? "PASS" : "MISMATCH", d->name, ms, bad);
   free(ref);
   free(got);
   mlp_work_free(&w);
   mlp_params_free(&p);
   return dv->offline ? 0 : ok ? 0 : 3;
}

/* words of the four weight tensors that differ as floats (-0 equals +0; a NaN never matches) */
static size_t
param_mismatch(const struct mlp_shape *s, const struct mlp_params *a, const struct mlp_params *b)
{
   const float *ta[4] = { a->W1, a->b1, a->W2, a->b2 }, *tb[4] = { b->W1, b->b1, b->W2, b->b2 };
   const size_t n[4] = { (size_t)s->in * s->hid, s->hid, (size_t)s->hid * s->out, s->out };
   size_t bad = 0;
   for (unsigned t = 0; t < 4; t++)
      for (size_t i = 0; i < n[t]; i++)
         bad += !(ta[t][i] == tb[t][i]);
   return bad;
}

static unsigned
count_nonfinite(const float *v, size_t n)
{
   unsigned bad = 0;
   for (size_t i = 0; i < n; i++)
      bad += !isfinite(v[i]);
   return bad;
}

/* --bench NAME|all: each kernel's per-launch cost, separated from the submit + fence wait a lone launch also pays */
static int
run_bench(struct dev *dv, const struct opts *o, const struct mlp_data *data, const struct mlp_params *init)
{
   enum { ROUNDS = 5 };
   const struct mlp_shape *s = &o->s;
   struct mlp_work w;
   struct mlp_params p;
   mlp_work_alloc(s, &w);
   mlp_params_alloc(s, &p);
   mlp_params_copy(s, &p, init);
   /* realistic step-0 inputs, as --single */
   gemm_ref(&dv->g[K_H], w.H, data->Xtr, p.W1, p.b1, NULL, 1.0f, 0.0f, o->fused);
   gemm_ref(&dv->g[K_D2], w.D2, w.H, p.W2, p.b2, data->Ttr, mlp_d2_alpha(s), 0.0f, o->fused);
   gemm_ref(&dv->g[K_D1], w.D1, w.D2, p.W2, NULL, w.H, 1.0f, 0.0f, o->fused);
   write_params(dv, s, &p);
   dev_write(dv, dv->l.h, w.H, sizeof(float) * s->batch * s->hid);
   dev_write(dv, dv->l.d2, w.D2, sizeof(float) * s->batch * s->out);
   dev_write(dv, dv->l.d1, w.D1, sizeof(float) * s->batch * s->hid);

   const unsigned R = o->reps;
   int rc = 0;
   unsigned timed = 0;
   for (unsigned k = 0; k < MLP_KERNELS && !rc; k++) {
      if (strcmp(o->bench, "all") && strcmp(o->bench, kname[k]))
         continue;
      const struct gemm_desc *d = &dv->g[k];
      const struct gargs ga = step_args(s, &dv->l, k, 0, o->lr);
      double t1[ROUNDS], tr[ROUNDS], tb[ROUNDS];
      launch(dv, k, &ga); /* warm-up */
      bool ok = finish(dv);
      for (unsigned r = 0; ok && r < ROUNDS; r++) {
         double t0 = now_ms();
         launch(dv, k, &ga);
         if (!(ok = finish(dv)))
            break;
         t1[r] = now_ms() - t0;
         t0 = now_ms();
         for (unsigned i = 0; i < R; i++)
            launch(dv, k, &ga);
         tb[r] = now_ms() - t0; /* building the R grids' commands on the CPU */
         ok = finish(dv);
         tr[r] = now_ms() - t0;
      }
      if (!ok) {
         printf("{\"result\": \"TIMEOUT\", \"phase\": \"bench\", \"kernel\": \"%s\"}\n", d->name);
         rc = 4;
         break;
      }
      const double m1 = median(t1, ROUNDS), mr = median(tr, ROUNDS), mb = median(tb, ROUNDS);
      const double per = (mr - m1) / (R - 1);
      const double flops = (d->flags & G_A_ONES) ? (double)d->M * d->N * d->K : 2.0 * d->M * d->N * d->K;
      printf("{\"phase\": \"bench\", \"kernel\": \"%s\", \"reps\": %u, \"threads\": %u, \"mflop\": %.3f, "
             "\"one_launch_submit_ms\": %.4f, \"reps_submit_ms\": %.4f, \"build_ms_per_launch\": %.4f, "
             "\"ms_per_launch\": %.4f, \"gflops\": %.3f}\n",
             d->name, R, d->N / d->vn * d->M, flops / 1e6, m1, mr, mb / R, per, per > 0 ? flops / per / 1e6 : 0.0);
      timed++;
   }

   unsigned nonfinite = 0, bad = 0;
   if (!rc) {
      struct mlp_params q;
      struct mlp_work v;
      mlp_params_alloc(s, &q);
      mlp_work_alloc(s, &v);
      read_params(dv, s, &q);
      dev_read(dv, dv->l.h, v.H, sizeof(float) * s->batch * s->hid);
      dev_read(dv, dv->l.d2, v.D2, sizeof(float) * s->batch * s->out);
      dev_read(dv, dv->l.d1, v.D1, sizeof(float) * s->batch * s->hid);
      nonfinite = count_nonfinite(q.W1, (size_t)s->in * s->hid) + count_nonfinite(q.b1, s->hid) +
                  count_nonfinite(q.W2, (size_t)s->hid * s->out) + count_nonfinite(q.b2, s->out) +
                  count_nonfinite(v.H, (size_t)s->batch * s->hid) + count_nonfinite(v.D2, (size_t)s->batch * s->out) +
                  count_nonfinite(v.D1, (size_t)s->batch * s->hid);
      bad = canary_damage(dv);
      mlp_params_free(&q);
      mlp_work_free(&v);
   }
   const bool pass = !rc && timed && !nonfinite && !bad;
   printf("{\"result\": \"%s\", \"mode\": \"bench\", \"kernels\": %u, \"reps\": %u, \"launches\": %u, "
          "\"nonfinite\": %u, \"canary_damaged_words\": %u}\n",
          rc ? "TIMEOUT" : dv->offline ? "OFFLINE" : pass ? "PASS" : "MISMATCH", timed, R, dv->launches, nonfinite,
          bad);
   mlp_work_free(&w);
   mlp_params_free(&p);
   return rc ? rc : dv->offline ? 0 : pass ? 0 : 3;
}

static void
launch_step(struct dev *dv, const struct mlp_shape *s, unsigned bi, float lr)
{
   for (unsigned k = 0; k < MLP_KERNELS; k++) {
      const struct gargs ga = step_args(s, &dv->l, k, bi, lr);
      launch(dv, k, &ga);
   }
}

static int
run_device(const struct opts *o, const struct mlp_data *data, const struct mlp_params *init)
{
   const struct mlp_shape *s = &o->s;
   struct dev dv = { 0 };
   if (dev_open(&dv, o, data) < 0) {
      dev_close(&dv);
      printf("{\"result\": \"SETUP_FAILED\"}\n");
      return 2;
   }
   if (o->single) {
      unsigned k = MLP_KERNELS;
      for (unsigned i = 0; i < MLP_KERNELS; i++)
         if (!strcmp(o->single, kname[i]))
            k = i;
      if (k == MLP_KERNELS) {
         fprintf(stderr, "--single: one of h d2 d1 w2 b2 w1 b1\n");
         dev_close(&dv);
         return 2;
      }
      const int rc = run_single(&dv, o, data, init, k);
      dev_close(&dv);
      return rc;
   }
   if (o->bench) {
      bool known = !strcmp(o->bench, "all");
      for (unsigned i = 0; i < MLP_KERNELS; i++)
         known |= !strcmp(o->bench, kname[i]);
      if (!known) {
         fprintf(stderr, "--bench: all or one of h d2 d1 w2 b2 w1 b1\n");
         dev_close(&dv);
         return 2;
      }
      const int rc = run_bench(&dv, o, data, init);
      dev_close(&dv);
      return rc;
   }

   const unsigned nb = o->n_train / s->batch, train_rows = o->n_train < 1024 ? o->n_train : 1024;
   unsigned *order = malloc(sizeof(unsigned) * nb);
   struct mlp_params cpu, old, devp;
   struct mlp_work w, dw;
   mlp_params_alloc(s, &cpu);
   mlp_params_alloc(s, &old);
   mlp_params_alloc(s, &devp);
   mlp_work_alloc(s, &w);
   mlp_work_alloc(s, &dw);
   bool ok = true;
   int fma_fused = -1;
   double *submit_ms = NULL; /* before any goto out_timeout */

   /* ---- lockstep: each step from the device's own weights, every tensor against the CPU mirror */
   write_params(&dv, s, init);
   mlp_batch_order(nb, o->seed, 0, order);
   for (unsigned st = 0; st < o->check; st++) {
      const unsigned bi = order[st % nb];
      const float *X = data->Xtr + (size_t)bi * s->batch * s->in, *T = data->Ttr + (size_t)bi * s->batch * s->out;
      read_params(&dv, s, &old);
      mlp_params_copy(s, &cpu, &old);
      poison(&dv, dv.l.h, (size_t)s->batch * s->hid);
      poison(&dv, dv.l.d2, (size_t)s->batch * s->out);
      poison(&dv, dv.l.d1, (size_t)s->batch * s->hid);

      const double t0 = now_ms();
      launch_step(&dv, s, bi, o->lr);
      if (!finish(&dv)) {
         printf("{\"result\": \"TIMEOUT\", \"phase\": \"check\", \"step\": %u}\n", st);
         ok = false;
         goto out_timeout;
      }
      const double ms = now_ms() - t0;
      mlp_step_ref(s, dv.g, &cpu, &w, X, T, o->lr, o->fused);

      dev_read(&dv, dv.l.h, dw.H, sizeof(float) * s->batch * s->hid);
      dev_read(&dv, dv.l.d2, dw.D2, sizeof(float) * s->batch * s->out);
      dev_read(&dv, dv.l.d1, dw.D1, sizeof(float) * s->batch * s->hid);
      read_params(&dv, s, &devp);
      printf("{\"phase\": \"check\", \"step\": %u, \"batch\": %u, \"step_ms\": %.3f}\n", st, bi, ms);

      struct {
         const char *name;
         const float *got, *ref, *old;
         size_t n;
      } t[] = {
         { "H", dw.H, w.H, NULL, (size_t)s->batch * s->hid },
         { "D2", dw.D2, w.D2, NULL, (size_t)s->batch * s->out },
         { "D1", dw.D1, w.D1, NULL, (size_t)s->batch * s->hid },
         { "W2", devp.W2, cpu.W2, old.W2, (size_t)s->hid * s->out },
         { "b2", devp.b2, cpu.b2, old.b2, s->out },
         { "W1", devp.W1, cpu.W1, old.W1, (size_t)s->in * s->hid },
         { "b1", devp.b1, cpu.b1, old.b1, s->hid },
      };
      for (unsigned i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
         const struct cmp c = cmp_tensors(t[i].got, t[i].ref, t[i].n);
         print_cmp("check", st, t[i].name, &c);
         ok &= judge(&c, TOL_REL);
         if (t[i].old) {
            /* the update itself (new - old): the gradient times -lr; exact subtraction for small updates */
            float *dg = malloc(sizeof(float) * t[i].n), *dr = malloc(sizeof(float) * t[i].n);
            for (size_t j = 0; j < t[i].n; j++) {
               dg[j] = t[i].got[j] - t[i].old[j];
               dr[j] = t[i].ref[j] - t[i].old[j];
            }
            char nm[32];
            snprintf(nm, sizeof(nm), "delta_%s", t[i].name);
            const struct cmp cd = cmp_tensors(dg, dr, t[i].n);
            print_cmp("check", st, nm, &cd);
            ok &= judge(&cd, TOL_DELTA_REL);
            free(dg);
            free(dr);
         }
      }
      if (st == 0) {
         /* which multiply-add the hardware does: compare H with the fused and the unfused CPU arithmetic */
         float *hf = malloc(sizeof(float) * s->batch * s->hid), *hu = malloc(sizeof(float) * s->batch * s->hid);
         gemm_ref(&dv.g[K_H], hf, X, old.W1, old.b1, NULL, 1.0f, 0.0f, 1);
         gemm_ref(&dv.g[K_H], hu, X, old.W1, old.b1, NULL, 1.0f, 0.0f, 0);
         const struct cmp cf = cmp_tensors(dw.H, hf, (size_t)s->batch * s->hid);
         const struct cmp cu = cmp_tensors(dw.H, hu, (size_t)s->batch * s->hid);
         printf("{\"phase\": \"fma_probe\", \"exact_vs_fused\": %u, \"exact_vs_unfused\": %u, \"n\": %u}\n",
                cf.exact, cu.exact, cf.n);
         fma_fused = cf.exact > cu.exact ? 1 : cu.exact > cf.exact ? 0 : -1;
         free(hf);
         free(hu);
      }
   }

   /* ---- free run from the initial weights: device and CPU mirror side by side, same batches */
   double test_start = 0, dev_test = 0, cpu_test = 0;
   double cpu_ms = 0;
   submit_ms = calloc(o->steps / o->per_submit + 1, sizeof(double));
   unsigned submits = 0;
   long first_mismatch_step = -1; /* the end of the first submit after which device and mirror weights differ */
   size_t mismatch_words = 0, mismatch_max = 0;
   if (o->steps) {
      write_params(&dv, s, init);
      mlp_params_copy(s, &cpu, init);
      test_start = mlp_loss(s, init, data->Xte, data->Tte, o->n_test);
      printf("{\"phase\": \"train\", \"step\": 0, \"dev_test\": %.6f, \"cpu_test\": %.6f}\n", test_start, test_start);
      unsigned *bis = malloc(sizeof(unsigned) * o->per_submit);
      for (unsigned st = 0; st < o->steps; st += o->per_submit) {
         /* this submit's batches (a new shuffled order at every epoch start), used by device and CPU alike */
         for (unsigned j = 0; j < o->per_submit; j++) {
            const unsigned sj = st + j;
            if (sj % nb == 0)
               mlp_batch_order(nb, o->seed, sj / nb, order);
            bis[j] = order[sj % nb];
         }
         const double t0 = now_ms();
         for (unsigned j = 0; j < o->per_submit; j++)
            launch_step(&dv, s, bis[j], o->lr);
         if (!finish(&dv)) {
            printf("{\"result\": \"TIMEOUT\", \"phase\": \"train\", \"step\": %u}\n", st);
            ok = false;
            free(bis);
            goto out_timeout;
         }
         submit_ms[submits++] = (now_ms() - t0) / o->per_submit;
         const double c0 = now_ms();
         for (unsigned j = 0; j < o->per_submit; j++)
            mlp_step_ref(s, dv.g, &cpu, &w, data->Xtr + (size_t)bis[j] * s->batch * s->in,
                         data->Ttr + (size_t)bis[j] * s->batch * s->out, o->lr, o->fused);
         cpu_ms += now_ms() - c0;
         const unsigned done = st + o->per_submit;
         /* every submit (outside the timed part): all device weights against the mirror's, word by word */
         read_params(&dv, s, &devp);
         mismatch_words = param_mismatch(s, &devp, &cpu);
         if (mismatch_words > mismatch_max)
            mismatch_max = mismatch_words;
         if (mismatch_words && first_mismatch_step < 0)
            first_mismatch_step = done;
         if (done % o->log == 0 || done == o->steps) {
            dev_test = mlp_loss(s, &devp, data->Xte, data->Tte, o->n_test);
            cpu_test = mlp_loss(s, &cpu, data->Xte, data->Tte, o->n_test);
            const struct cmp cw = cmp_tensors(devp.W1, cpu.W1, (size_t)s->in * s->hid);
            printf("{\"phase\": \"train\", \"step\": %u, \"dev_train\": %.6f, \"cpu_train\": %.6f, "
                   "\"dev_test\": %.6f, \"cpu_test\": %.6f, \"W1_rel_diff\": %.3g, \"param_mismatch_words\": %zu, "
                   "\"dev_ms_per_step\": %.4f}\n",
                   done, mlp_loss(s, &devp, data->Xtr, data->Ttr, train_rows),
                   mlp_loss(s, &cpu, data->Xtr, data->Ttr, train_rows), dev_test, cpu_test, cw.rel_norm,
                   mismatch_words, submit_ms[submits - 1]);
         }
      }
      free(bis);
      const bool learned = dev_test < 0.5 * test_start;
      const bool agrees = fabs(dev_test - cpu_test) <= 0.02 * cpu_test;
      if (!dv.offline)
         ok &= learned && agrees;
      printf("{\"phase\": \"train-summary\", \"learned\": %s, \"agrees_with_cpu\": %s}\n", learned ? "true" : "false",
             agrees ? "true" : "false");
   }

   {
      const unsigned bad = canary_damage(&dv);
      ok &= !bad;
      const double first = submits ? submit_ms[0] : 0;
      const double med = submits > 1 ? median(submit_ms + 1, submits - 1) : first;
      printf("{\"result\": \"%s\", \"mode\": \"%s\", \"check_steps\": %u, \"train_steps\": %u, \"per_submit\": %u, "
             "\"launches\": %u, \"hw_fma\": \"%s\", \"mirror\": \"%s\", \"cpu\": %d, \"test_loss_start\": %.6f, "
             "\"dev_test_end\": %.6f, \"cpu_test_end\": %.6f, \"bit_identical\": %s, \"first_mismatch_step\": %ld, "
             "\"param_mismatch_words_end\": %zu, \"param_mismatch_words_max\": %zu, "
             "\"dev_ms_per_step_median\": %.4f, \"dev_ms_per_step_first_submit\": %.4f, "
             "\"cpu_mirror_ms_per_step\": %.4f, \"canary_damaged_words\": %u}\n",
             dv.offline ? "OFFLINE" : ok ? "PASS" : "MISMATCH", dv.offline ? "offline" : "npu", o->check, o->steps,
             o->per_submit, dv.launches, fma_fused == 1 ? "fused" : fma_fused == 0 ? "unfused" : "unknown",
             o->fused ? "fused" : "unfused", o->cpu, test_start, dev_test, cpu_test,
             o->steps && first_mismatch_step < 0 ? "true" : "false", first_mismatch_step, mismatch_words,
             mismatch_max, med, first, o->steps ? cpu_ms / o->steps : 0.0, bad);
   }
   free(submit_ms);
   free(order);
   mlp_params_free(&cpu);
   mlp_params_free(&old);
   mlp_params_free(&devp);
   mlp_work_free(&w);
   mlp_work_free(&dw);
   dev_close(&dv);
   return dv.offline ? 0 : ok ? 0 : 3;

out_timeout:
   free(submit_ms);
   free(order);
   dev_close(&dv);
   return 4;
}

int
main(int argc, char **argv)
{
   struct opts o;
   if (parse(argc, argv, &o) < 0)
      return 2;
   setvbuf(stdout, NULL, _IOLBF, 0);
   if (o.cpu >= 0) {
      /* before anything else, so Mesa's threads (if any) inherit it */
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(o.cpu, &set);
      if (sched_setaffinity(0, sizeof(set), &set)) {
         perror("sched_setaffinity");
         return 2;
      }
      printf("pinned to CPU %d (%s)\n", o.cpu, o.cpu >= 2 ? "A73" : "A53");
   }

   struct mlp_data data;
   struct mlp_params init;
   mlp_make_data(&o.s, o.n_train, o.n_test, o.seed, &data);
   mlp_params_alloc(&o.s, &init);
   mlp_init_params(&o.s, o.seed, &init);
   printf("mlp_train: %u -> %u (ReLU) -> %u, batch %u, train %u, test %u rows, lr %g, seed %llu, mirror %s\n", o.s.in, o.s.hid,
          o.s.out, o.s.batch, o.n_train, o.n_test, o.lr, (unsigned long long)o.seed, o.fused ? "fused" : "unfused");

   const int rc = o.cpu_only ? run_cpu_only(&o, &data, &init) : run_device(&o, &data, &init);
   mlp_params_free(&init);
   free(data.Xtr);
   free(data.Ttr);
   return rc;
}
