/*
 * jb_prefill.c (2026-11-23, LLM engine): one prompt chunk end to end in C, no Python between the steps.
 * Tokens 1..T through every layer: RMSNorm -> planar int8 -> qkv step -> q / k / v + RoPE (position 0's K / V from the
 * .jbp0 file: position 0 only attends to itself, so it is computed once, on the CPU, elsewhere) -> causal attention ->
 * o step -> residual -> RMSNorm -> gateup step -> SiLU * up, block FWHT, down's planar int8 -> down step -> residual;
 * then the final norm and the tied head. The CPU glue is llm/l3/glue/jb_glue.c (compiled in); the steps go to
 *   --npu  the NPU through the packs (jb_engine's compile / invoke / read-out code, included below), or
 *   --ref  a CPU int8 reference of every job (the packs' own arithmetic: exact, for checking without the NPU).
 * Inputs: PACK_DIR (real_packs.py packs, 256 tokens), AUX (glue/export_aux.py model.jba) and PROMPT (<text>.jbp0: the
 * 257 token ids and position 0's K / V per layer). Output: logits of tokens 1..T (--all) or of the last one.
 * Usage: jb_prefill [--npu|--ref] [--readout copy|zero] [--offline] [--all] [--repeat N] [--dump DIR] [--out LOGITS] PACK_DIR AUX PROMPT
 *   --repeat N: the chunk N times in one process (steady-state timing; every repeat's logits must equal the first's)
 *   --generate N: then N tokens greedily, one at a time on the CPU (decode_step: int8 weights kept in RAM, float
 *     activations quantized to int16 per GEMV (JB_DECODE_Q16=0: float), KV cache filled by the chunk); --teacher LOGITS: a check of the decode path - positions 0..T of the
 *     prompt through decode_step one by one (its own cache), logits of 1..T written to LOGITS (compare with --all),
 *     position 0's K / V compared with the prompt file's
 *   JB_DECODE_COEF=1 (NPU backend): decode reads the int8 weights straight from the NPU's coefficient buffers (mesa-llm
 *     etna_ml_llm_coefs(); ETNA_ML_CACHED_COEFFS=1 makes them CPU-cached), so they are not kept a second time; the
 *     same bits as the kept-weights int16 decode. --coef-check: decode every job's buffer and compare it with the
 *     pack's weights, each pack right after its compile (no extra memory)
 * Build: llm/l3/build_jb_run.sh jb_prefill (adds -fopenmp for the glue)
 *
 * 2026-11-26 (Alta Chat agent): OFFSET CHUNKS + CACHE SLOTS. chunk() takes p0: its rows 1..T are positions p0+1..p0+T
 * (RoPE from p0+1, causal attention over the cache's positions 0..p0 + the chunk's own), and writes their K / V at
 * p0+1..; p0 = 0 is the old path, unchanged. --serve now runs every T new tokens as an NPU chunk wherever they fall
 * (was: only positions 0..T on the NPU, everything after as CPU decode steps, ~250 ms per token on the 1.7B). Near a
 * slot's end the chunk starts earlier (p0 = cap - T - 1) and recomputes a few cached positions, so no padding rows.
 *   --slots N0,N1,..: several caches (serve: "SLOT k" picks one for the connection's next GENs; default one slot of
 *     --ctx); e.g. the chat and the agent's tool planner each keep their own prefix.
 *   --offset-test P --tokens FILE (int32 ids, >= P+T+1): positions 0..P+T teacher-forced through decode, then the
 *     chunk at p0 = P and at p0 = 0, each chunk's T logits compared with decode's (KL, top-1, max |diff|).
 *     --out BASE (2026-12-02): BASE.{decode,chunk}-p{P,0}.f32 = those logits [T, V].
 *   JB_SERVE_REF_CHUNK=1: --serve --ref uses (CPU reference) chunks too, to test the serving loop without the NPU.
 *
 * 2026-11-30 (AXI SRAM consumers, track A "A3"): --readout zero. The glue reads each step's outputs where the NPU
 * wrote them (mesa-llm test-tree hook etna_ml_subgraph_map_output, skip_fini = true): CPU_PREP (wait + the kernel's
 * invalidate) and no CPU_FINI, i.e. no copy into the pack's buffers and no clean pass over the NPU's buffers. Correct
 * because the CPU only reads them: nothing in the engine writes an NPU output buffer (ref_step writes the pack's own
 * buffers), and every step's outputs are consumed before the next NPU step (shared tensor buffers included). Signed
 * outputs come as byte ^ 0x80; the glue's _x entry points flip them while transposing (bit-identical results,
 * glue/test_flip.c). Default: --readout copy (the Gallium read_output, as before).
 *   JB_OFFLINE_FILL=1 (with --offline only): the fake NPU's output buffers get the CPU reference's outputs, so an
 *     offline run checks the whole read-out path: both --readout modes must give the --ref logits bit for bit.
 *
 * 2026-12-01 (Jordan: the PS3 / Cell SPE comparison): PAIRED CHUNKS. chunk() is now seg() (the glue between two steps)
 * run straight through, bit-identical to before; chunk_pair() interleaves two chunks A (p0) and B (p0 + T) step by
 * step, so the CPU glue of one runs while the NPU computes the other's step (until now the NPU and the CPU took turns:
 * 1.7B chunk ~0.84 s NPU + ~1.2 s glue). Uses the proven 256-token packs; each stream copies its outputs into its own
 * buffer (the other stream reruns the same step into the same NPU buffers right after). Needs the cache.
 *   --pair-test P --tokens IDS.i32 [--all] [--repeat N]: decode 0..P, then per repeat chunk(A) + chunk(B) and
 *     chunk_pair(A, B); logits and cache rows must be bit-identical (rows poisoned before each run); times both.
 *   --serve ... --pair: a prompt segment of >= T + 1 new tokens runs its first two chunks as a pair (when both fit the
 *     slot without the near-end shift and the second is worth a chunk by the usual rule); PREFILL line unchanged, the
 *     info JSON says "pair": 1. Off by default.
 *
 * 2026-12-02 (planner LoRA, ~/alta-npu/lora/HANDOFF.md step 4): LoRA SIDE PATH. A LoRA on q / k / v (a skill that
 * replaces a long system prompt) runs in float on the CPU beside the qkv step; the int8 packs are not touched. Per token
 * and layer u = A' x (x: the step's float input, the normalized residual before the 8-bit quantization), then
 * q | k | v += B'_t u_t on the dequantized step output, before RoPE: in the chunk (jbg_qkv_rope_add) and in decode (after
 * the qkv GEMV), so position 0 and generated tokens get it too. A' / B' = the adapter's factors rotated like the
 * weights (lora/export_adapter.py: JBA1 file, factored = the simulator's rotated full delta).
 *   --lora FILE[@SLOT]: --serve: the adapter of that cache slot (default 0; e.g. @1 = the agent's planner), so a slot's
 *     cached keys / values always match its adapter; SAVE / LOAD files of the slot carry the adapter in their
 *     fingerprint; the info JSON lists "lora": {"slot": "name"}. --offset-test / --pair-test: the whole run. Not with a
 *     PROMPT file (its position-0 K / V were computed without the adapter).
 *   --lora-check: the C side path on the file's test vector against the exported full delta, every layer; then exit.
 *   No --lora: the same bits as before (jbg_qkv_rope_x = jbg_qkv_rope_add with no addend).
 *   JB_SERVE_REF_CHUNK=2: like 1, and every prompt segment of 2+ new tokens is a chunk (tests the 8-bit chunk path on
 *     short prompts, which the timing rule would give to decode).
 *
 * 2026-12-03 (Alta Chat topic probe, ~/alta-npu/chat/PROBE-PLAN.md; Jordan: "a small neural net to help the model stay
 * on topic"): --probe FILE. Three small MLP heads (chat/probe_export.py) read the state entering layer `layer` (x /
 * rms(x), the residual after `layer` layers): is a source passage about the question, is a reply sentence about the
 * thing asked, is it backed by the notes. --serve keeps every computed position's state per slot ([cap, D] floats):
 * the chunk path at the end of layer `layer` - 1 (after the down scatter: the NPU's output, no extra NPU job; per
 * stream, so --pair too), decode at the start of layer `layer` (the same rmsnorm). A request
 *   SCORE tag a b [a b ..]   (positions a..b-1 of this connection's slot; at most 24 spans)
 * is answered "SCORES tag" + per span the three heads' logits (source subject support; "nan nan nan": a position has no
 * state: LOADed from a file, or not computed yet). Between GENs at once; during generation (read between tokens, like
 * STOP) as soon as the span's last position is decoded, the rest before END. Cost: the span's mean, one FWHT (Q back),
 * 3 x hidden x D multiply-adds. The info JSON gains "probe": {"name", "layer"}.
 *   --probe-check: the C heads on the file's test state (rotated forward, then back) against numpy's scores; then exit.
 *   No --probe: every hook is skipped (b->prec NULL), the same bits as before. Needs a power-of-two D (FWHT Q).
 *
 * 2026-12-03 (Jordan: "keep the board learning"; ~/alta-npu/training/probe/README.md): --probe-log FILE. Every span a
 * SCORE answers with numbers also appends one record to FILE: a 96-byte header (struct probe_log_hdr: "JBPL", version
 * 1, D, layer, the span a b, its index in the SCORE line, a record counter, CLOCK_MONOTONIC ms, the three logits
 * unrounded, how many of the span's positions got their state from CPU decode steps rather than a chunk (pval 2 vs 1:
 * the two paths give slightly different 8-bit states), the GEN requests taken so far, the tag; tags are any non-space
 * token of at most 31 characters, as before) and
 * then v, the span's mean state in the model's basis (D floats): exactly the heads' input, so the board's own 8-bit
 * NPU states become training data for the heads with no extra NPU job. 8288 bytes per span on the 1.7B. The file is
 * opened O_APPEND, mode 0600; --probe-log-max-gb N (default 16) stops logging before the file passes N GB (Jordan:
 * "limit the learning file size data to 10~20GB"); a failed write stops it too; SCORES lines are unchanged either
 * way. --probe-check --probe-log FILE writes the check state's record (tag "probe-check": a CPU-only format test).
 * The info JSON's "probe" gains "log": 1. Needs --probe. No --probe-log: the same bits as before.
 *
 * 2026-12-09 (Jordan: "Could Google's TurboQuant compress Alta Chat's KV cache so the context window can grow?";
 * step 1 = npu-llm/runs/kvq-20261209, the numpy simulation that picked the format): JB_KVQ=1, the k6v4 decode cache
 * (glue/jb_kvq.c). Each key / value vector is rotated (64-point Hadamard after per-(layer, head, side) random signs)
 * and stored as Lloyd-Max codes, keys 6 bits and values 4 bits, plus one half scale: 50 + 34 bytes per head and
 * position instead of 128 + 128 (the 1.7B: 63 KiB per position, was 192). The newest JB_KVQ_W (default 128; 0 = none)
 * real positions are also kept as halves in a ring per slot and layer (the simulation's "+r128": KL 0.0011-0.004 vs an fp32 cache
 * on the 1.7B, top-1 98%, against 0.04-0.27 without the window at 4 bits). Decode attention reads the codes directly
 * (q rotated once per head, values summed in the rotated basis); prompt chunks decode the cached rows to float where
 * the half cache was widened. SAVE / LOAD files keep the code rows (header esz 0x0604, field "zero" = the format
 * version), not the ring: a LOADed prefix is read from its codes. The info JSON gains "kvq": {"window": W}. Needs head
 * size 64. Without JB_KVQ: the same bits as before (the half / float caches are unchanged). The window's tags are per
 * layer (b7be9741 had one set for all layers: chunk_pair then depended on timing); --pair-test restores the window
 * before each run and hashes it after (pair = serial: logits, rows and window). Measurements: llm/DESIGN.md.
 */
#include <stdarg.h>
#include <ctype.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#define main jb_engine_main
#include "jb_engine.c"
#undef main
#include "glue/jb_glue.c"
#include "etnaviv_ml_llm.h"                        /* mesa-llm test tree: etna_ml_llm_coefs() (the NPU's weights) */

/* ---- JBA1 records (glue/export_aux.py) ---- */
struct rec {
   char name[48];
   uint32_t dtype, ndim, dims[4];
   uint64_t nbytes;
   void *data;
};

struct jba {
   unsigned n;
   struct rec *r;
};

/* the file is mapped, not copied: the records point into the mapping (page cache the kernel can drop and re-read:
 * the 1.7B's 200 MB of bf16 embeddings stay out of the process's anonymous memory, next to 1.7 GB of NPU buffers) */
static bool
read_jba(const char *path, struct jba *a)
{
   int fd = open(path, O_RDONLY | O_CLOEXEC);
   struct stat st;
   if (fd < 0 || fstat(fd, &st)) {
      fprintf(stderr, "%s: cannot open\n", path);
      return false;
   }
   uint8_t *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);
   if (m != MAP_FAILED)
      madvise(m, st.st_size, MADV_WILLNEED);      /* read it in now, while the packs load and compile (2026-11-24:
                                                   * the 1.7B head paged its 201 MB of embeddings in from the SD
                                                   * card: 1.3-5.8 s) */
   if (m == MAP_FAILED || st.st_size < 4 || memcmp(m, "JBA1", 4)) {
      fprintf(stderr, "%s: not a JBA1 file\n", path);
      return false;
   }
   unsigned cap = 64;
   a->n = 0;
   a->r = malloc(cap * sizeof(*a->r));
   size_t o = 4;
   while (o + 80 <= (size_t)st.st_size) {
      struct rec r;
      memcpy(r.name, m + o, 48);
      memcpy(&r.dtype, m + o + 48, 4);
      memcpy(&r.ndim, m + o + 52, 4);
      memcpy(r.dims, m + o + 56, 16);
      memcpy(&r.nbytes, m + o + 72, 8);
      o += 80;
      if (o + r.nbytes > (size_t)st.st_size) {
         fprintf(stderr, "%s: short record %.48s\n", path, r.name);
         return false;
      }
      r.data = m + o;                             /* 8-byte aligned? records are copied where alignment matters */
      o += r.nbytes;
      if (a->n == cap)
         a->r = realloc(a->r, (cap *= 2) * sizeof(*a->r));
      a->r[a->n++] = r;
   }
   return true;
}

static struct rec *
find(struct jba *a, const char *name)
{
   for (unsigned i = 0; i < a->n; i++)
      if (!strncmp(a->r[i].name, name, 48))
         return &a->r[i];
   return NULL;
}

static void *
need(struct jba *a, const char *name, uint32_t dtype)
{
   struct rec *r = find(a, name);
   if (!r || r->dtype != dtype) {
      fprintf(stderr, "aux: record %s missing or wrong type\n", name);
      exit(2);
   }
   if (((uintptr_t)r->data & 15) && r->nbytes < (64u << 20)) {   /* unaligned small record: an aligned copy, once */
      void *c = aligned_alloc(16, (r->nbytes + 15) & ~(size_t)15);
      memcpy(c, r->data, r->nbytes);
      r->data = c;
   }
   return r->data;
}

/* ---- one step: its pack, its jobs' row maps, scales ---- */
struct step {
   struct pack *k;
   int nj, ic;
   float sx;
   int zx;
   const int32_t *rows[64];
   int n[64], col[64], wic[64];   /* job rows, its first input channel (split pieces), its input width */
   float sw[64], sy[64];
   int zy[64];
   const int8_t *w[64];           /* the job's int8 weights (ref backend) */
   struct jbg_coef cf[64];        /* the job's weights as the NPU holds them (NPU backend; decode, --coef-check) */
   const int8_t *lv[64];          /* the job's outputs: planar [n, T] (the pack's buffers, or the NPU's with --readout zero) */
   int flip;                      /* 0x80: lv are the NPU's raw bytes (signed: level ^ 0x80), 0: int8 levels */
   long ts[64], js[64];
   double t_npu, t_ro;
};

static void
step_setup(struct step *S, struct pack *k, struct jba *aux, int layer, int T)
{
   memset(S, 0, sizeof(*S));
   S->k = k;
   struct jb_tensor *in = &k->T[k->in_idx];
   S->ic = in->dims[1];                           /* planar input [1, C, H, W] */
   S->sx = in->scale;
   S->zx = in->zp;
   int split_first = -1, split_n = 0;
   for (unsigned i = 0; i < k->n_ops; i++)
      if (k->OPS[i].type == PIPE_ML_OPERATION_TYPE_SPLIT) {
         split_first = k->OPS[i].output_tensors[0]->index;
         split_n = k->OPS[i].output_count;
      }
   int piece_c = split_n ? S->ic / split_n : S->ic;
   for (unsigned i = 0; i < k->n_ops; i++) {
      struct pipe_ml_operation *op = &k->OPS[i];
      if (op->type != PIPE_ML_OPERATION_TYPE_CONVOLUTION)
         continue;
      int j = S->nj++;
      int ii = op->input_tensors[0]->index, wi = op->input_tensors[1]->index, oi = op->output_tensors[0]->index;
      S->col[j] = split_n && ii >= split_first && ii < split_first + split_n ? (ii - split_first) * piece_c : 0;
      S->n[j] = k->T[wi].dims[0];
      S->wic[j] = k->T[wi].dims[3];                /* weight tensor [n, 1, 1, ic] */
      S->sw[j] = k->T[wi].scale;
      S->w[j] = (const int8_t *)k->T[wi].data;
      S->sy[j] = k->T[oi].scale;
      S->zy[j] = k->T[oi].zp;
      char name[64];
      snprintf(name, sizeof(name), "rows.%d.%s.%d", layer, STEPS[k->step], j);
      S->rows[j] = need(aux, name, 2);
      S->lv[j] = k->outs[j];                      /* outputs in job order (tensor order = job order) */
      S->ts[j] = 1;
      S->js[j] = T;
   }
   (void)piece_c;
}

/* CPU int8 reference of one step: every job's planar output [n, T] from the planar input [ic, T], the packs'
 * arithmetic exactly (int32 accumulation, round(acc * sx * sw / sy) + zy in double, clip) */
static void
ref_step(struct step *S, const int8_t *in, int T, int8_t *const *outs)   /* outs[j]: job j's [n, T] */
{
   int16_t *x16 = malloc((size_t)S->ic * T * sizeof(int16_t));
   for (size_t i = 0; i < (size_t)S->ic * T; i++)
      x16[i] = (int16_t)(in[i] - S->zx);
   for (int j = 0; j < S->nj; j++) {
      int n = S->n[j], ic = S->wic[j];
      double scale = (double)S->sx * (double)S->sw[j] / (double)S->sy[j];
      int8_t *out = outs[j];
#pragma omp parallel for schedule(dynamic)
      for (int r = 0; r < n; r++) {
         int32_t acc[1024];
         for (int t = 0; t < T; t++)
            acc[t] = 0;
         const int8_t *wr = S->w[j] + (size_t)r * ic;
         for (int c = 0; c < ic; c++) {
            int32_t wv = wr[c];
            const int16_t *xr = x16 + (size_t)(S->col[j] + c) * T;
            for (int t = 0; t < T; t++)
               acc[t] += wv * xr[t];
         }
         for (int t = 0; t < T; t++) {
            double v = rint((double)acc[t] * scale) + S->zy[j];
            out[(size_t)r * T + t] = (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
         }
      }
   }
   free(x16);
}

struct ctx {
   bool ref;
   bool zero;                     /* --readout zero */
   bool fill;                     /* --offline + JB_OFFLINE_FILL=1: the CPU reference's outputs into the fake NPU's */
   struct pipe_screen *ps;
   struct pipe_context *pc;
   int T;
   bool bench;                    /* --glue-bench (2026-12-02): no NPU, no weights; synthetic step outputs */
   double bench_ms, bench_macs;   /* emulated NPU time per chunk, spread over the steps by their multiply-adds */
};

/* mesa-llm test-tree hook (etnaviv_ml.c, 2026-11-20 LLM engine R3), as in jb_run.c */
const void *etna_ml_subgraph_map_output(struct pipe_context *context, struct pipe_ml_subgraph *psubgraph,
                                        unsigned idx, unsigned *size, struct pipe_transfer **transfer,
                                        bool skip_fini);

/* offline test hook (2026-11-30): the fake NPU computes nothing, so write the CPU reference's outputs into its output
 * buffers as the NPU would (signed: level ^ 0x80), then poison the pack's buffers: every read-out must then give the
 * --ref logits */
static int
offline_fill(struct ctx *c, struct step *S, const int8_t *in)
{
   struct pack *k = S->k;
   int8_t *o8[64];
   for (int j = 0; j < S->nj; j++)
      o8[j] = (int8_t *)k->outs[j];
   ref_step(S, in, c->T, o8);
   for (unsigned o = 0; o < k->n_out && (int)o < S->nj; o++) {
      unsigned sz = 0;
      struct pipe_transfer *tr = NULL;
      uint8_t *p = (uint8_t *)etna_ml_subgraph_map_output(c->pc, k->sg, k->out_idx[o], &sz, &tr, true);
      size_t nb = (size_t)S->n[o] * c->T;
      if (!p || tr || sz < nb) {
         fprintf(stderr, "%s: output %u: offline fill failed\n", k->name, o);
         return 3;
      }
      for (size_t i = 0; i < nb; i++)
         p[i] = ((const uint8_t *)k->outs[o])[i] ^ (k->out_signed[o] ? 0x80 : 0);
      memset(k->outs[o], 0x55, nb);
   }
   return 0;
}

static int
run_step(struct ctx *c, struct step *S, int8_t *in)
{
   double a = now_ms();
   for (int j = 0; j < S->nj; j++)                /* the pack's own buffers unless the zero-copy read-out below */
      S->lv[j] = S->k->outs[j];
   S->flip = 0;
   if (c->bench) {                                /* the NPU's time, spun like the fence wait; workers idle */
      double macs = 0;
      for (int j = 0; j < S->nj; j++)
         macs += (double)S->n[j] * S->wic[j];
      double d = c->bench_macs > 0 ? c->bench_ms * macs / c->bench_macs : 0;
      while (now_ms() - a < d)
         ;
      S->t_npu += now_ms() - a;
      return 0;
   }
   if (c->ref) {
      int8_t *o8[64];
      for (int j = 0; j < S->nj; j++)
         o8[j] = (int8_t *)S->k->outs[j];
      ref_step(S, in, c->T, o8);
      S->t_npu += now_ms() - a;
      return 0;
   }
   struct pack *k = S->k;
   void *in_buf = in;
   c->pc->ml_subgraph_invoke(c->pc, k->sg, 1, &k->in_idx, &in_buf, &k->in_signed);
   struct pipe_fence_handle *fence = NULL;
   c->pc->flush(c->pc, &fence, 0);
   double f0 = now_ms();
   bool done;
   while (!(done = c->ps->fence_finish(c->ps, NULL, fence, 0)) && now_ms() - f0 < 3000)
      ;
   c->ps->fence_reference(c->ps, &fence, NULL);
   if (!done) {
      fprintf(stderr, "%s: fence wait timed out (3 s)\n", k->name);
      return 3;
   }
   if (c->fill && offline_fill(c, S, in))
      return 3;
   double b = now_ms();
   if (c->zero) {
      if ((int)k->n_out != S->nj) {
         fprintf(stderr, "%s: %u outputs for %d jobs: no zero-copy read-out\n", k->name, k->n_out, S->nj);
         return 3;
      }
      int flip = -1;
      for (unsigned o = 0; o < k->n_out; o++) {
         int f = k->out_signed[o] ? 0x80 : 0;
         if (flip >= 0 && f != flip) {
            fprintf(stderr, "%s: mixed signed / unsigned outputs: no zero-copy read-out\n", k->name);
            return 3;
         }
         flip = f;
         unsigned sz = 0;
         struct pipe_transfer *tr = NULL;
         const void *raw = etna_ml_subgraph_map_output(c->pc, k->sg, k->out_idx[o], &sz, &tr, true);
         if (!raw || tr || (size_t)sz < (size_t)S->n[o] * c->T) {
            fprintf(stderr, "%s: output %u: map_output failed (%u bytes, %d x %d needed)\n", k->name, o, sz, S->n[o],
                    c->T);
            return 3;
         }
         S->lv[o] = raw;
      }
      S->flip = flip < 0 ? 0 : flip;
   } else
      c->pc->ml_subgraph_read_output(c->pc, k->sg, k->n_out, k->out_idx, k->outs, k->out_signed);
   S->t_npu += b - a;
   S->t_ro += now_ms() - b;
   return 0;
}

static void
write_f32(const char *path, const float *a, size_t n)
{
   FILE *f = fopen(path, "wb");
   if (!f || fwrite(a, sizeof(float), n, f) != n)
      fprintf(stderr, "%s: write failed\n", path);
   if (f)
      fclose(f);
}

/* ---- one prompt chunk: tokens 1..T through every layer, then the final norm + tied head (2026-11-24: a function, so
 * one process can run several chunks: --repeat, and later the serving / decode loop) ---- */
struct model {
   int L, D, H, KV, hd, I, V, qpow2, bdown, T;
   float eps;
   const uint16_t *embed;
   const float *Q, *Hs, *normw;
   const double *inv_freq;
   const int32_t *rope;
   struct step *steps;
};

struct bufs {
   float *x, *a0, *q, *kk, *vv, *att, *xf, *lg;   /* xf [nl, D], lg [nl, V] */
   int8_t *in;
   void *kc, *vc;                                 /* decode KV cache, head-major [L][KV][cap][row] (NULL: none):
                                                   * float, IEEE half (kv16 = 1, JB_KV16=1: jbg_kv_store) or k6v4
                                                   * rows (kv16 = KVF_Q, JB_KVQ=1: jbg_kvq_store) */
   int cap, kv16;                                 /* kv16 = the cache format: 0 float, 1 half, KVF_Q k6v4 */
   uint16_t *rk, *rv;                             /* k6v4: the recent window's halves [L][KV][W][hd] (NULL: W = 0) */
   int32_t *rpos;                                 /* k6v4: [L][W] the position each window entry holds (-1: none) */
   int W;
   const struct lora *lora;                       /* the LoRA side path of the current slot (NULL: none) */
   float *ladd;                                   /* its qkv addend [T, (H + 2 KV) hd] (allocated on first use) */
   float *prec;                                   /* --probe: the current slot's states [cap, D] (NULL: none) */
   uint8_t *pval;                                 /* their valid flags [cap] */
};

/* ---- LoRA side path (2026-12-02; see the header). Cost per token and layer: R x D + sum n_t r_t multiply-adds
 * (q + v at rank 8: 53 K, next to the qkv step's 6.3 M). ---- */
#define LORA_RMAX 256
struct lora {
   char name[64];
   int R, r[3], o[3], n[3], c[3];                 /* q, k, v: rank, first qkv row, rows, first entry of u */
   const float **A, **B;                          /* A[l]: [R, D]; B[3 l + t]: [n_t, r_t] (NULL: t not adapted) */
   uint64_t fp;                                   /* fingerprint, mixed into the slot's SAVE / LOAD files */
   struct jba f;
};

static uint64_t fnv64(const void *p, size_t nbytes);

static struct lora *
lora_load(const char *path, int L, int D, int H, int KV, int hd, int qpow2, const float *Q)
{
   struct lora *lo = calloc(1, sizeof(*lo));
   if (!lo || !read_jba(path, &lo->f))
      return NULL;
   const int32_t *cfg = need(&lo->f, "cfg", 2), *rk = need(&lo->f, "ranks", 2);
   if (cfg[0] != L || cfg[1] != D || cfg[2] != H || cfg[3] != KV || cfg[4] != hd) {
      fprintf(stderr, "%s: made for another model (L %d D %d H %d KV %d hd %d)\n", path, cfg[0], cfg[1], cfg[2],
              cfg[3], cfg[4]);
      return NULL;
   }
   const size_t qn = qpow2 ? (size_t)D : (size_t)D * D;   /* signs, or the dense rotation */
   struct rec *qr = find(&lo->f, "Q");
   if (!qr || qr->nbytes != qn * sizeof(float) || memcmp(need(&lo->f, "Q", 0), Q, qn * sizeof(float))) {
      fprintf(stderr, "%s: made for another residual rotation than this aux file's\n", path);
      return NULL;
   }
   const int o0[3] = {0, H * hd, (H + KV) * hd}, n0[3] = {H * hd, KV * hd, KV * hd};
   int c = 0;
   for (int t = 0; t < 3; t++) {
      lo->r[t] = rk[t];
      lo->o[t] = o0[t];
      lo->n[t] = n0[t];
      lo->c[t] = c;
      c += rk[t] > 0 ? rk[t] : 0;
   }
   lo->R = c;
   if (c != cfg[5] || c < 1 || c > LORA_RMAX) {
      fprintf(stderr, "%s: bad ranks (%d %d %d, R %d)\n", path, rk[0], rk[1], rk[2], cfg[5]);
      return NULL;
   }
   lo->A = calloc(L, sizeof(*lo->A));
   lo->B = calloc(3 * (size_t)L, sizeof(*lo->B));
   uint64_t h = 1469598103934665603ULL ^ fnv64(rk, 3 * sizeof(int32_t));
   char nm[48];
   for (int l = 0; l < L; l++) {
      snprintf(nm, sizeof(nm), "A.%d", l);
      struct rec *r = find(&lo->f, nm);
      if (!r || r->dims[0] != (uint32_t)c || r->dims[1] != (uint32_t)D) {
         fprintf(stderr, "%s: %s missing or not [%d, %d]\n", path, nm, c, D);
         return NULL;
      }
      lo->A[l] = need(&lo->f, nm, 0);
      h = (h ^ fnv64(lo->A[l], (size_t)c * D * sizeof(float))) * 1099511628211ULL;
      for (int t = 0; t < 3; t++) {
         if (!lo->r[t])
            continue;
         snprintf(nm, sizeof(nm), "B.%d.%c", l, "qkv"[t]);
         r = find(&lo->f, nm);
         if (!r || r->dims[0] != (uint32_t)lo->n[t] || r->dims[1] != (uint32_t)lo->r[t]) {
            fprintf(stderr, "%s: %s missing or not [%d, %d]\n", path, nm, lo->n[t], lo->r[t]);
            return NULL;
         }
         lo->B[3 * l + t] = need(&lo->f, nm, 0);
         h = (h ^ fnv64(lo->B[3 * l + t], (size_t)lo->n[t] * lo->r[t] * sizeof(float))) * 1099511628211ULL;
      }
   }
   lo->fp = h ? h : 1;
   const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
   snprintf(lo->name, sizeof(lo->name), "%.63s", base);
   char *dot = strrchr(lo->name, '.');
   if (dot && !strcmp(dot, ".jba"))
      *dot = 0;
   for (char *s = lo->name; *s; s++)                /* it goes into the info JSON */
      if (!isalnum((unsigned char)*s) && *s != '-' && *s != '_' && *s != '.')
         *s = '_';
   return lo;
}

/* one token: y [(H + 2 KV) hd] += B' (A' xn), xn = the qkv step's float input */
static void
lora_row(const struct lora *lo, int l, const float *xn, float *y, int D)
{
   float u[LORA_RMAX];
   const float *A = lo->A[l];
   for (int j = 0; j < lo->R; j++)
      u[j] = dot_f32(A + (size_t)j * D, xn, D);
   for (int t = 0; t < 3; t++) {
      const int r = lo->r[t];
      if (!r)
         continue;
      const float *B = lo->B[3 * l + t], *ut = u + lo->c[t];
      float *yt = y + lo->o[t];
      for (int i = 0; i < lo->n[t]; i++) {
         const float *br = B + (size_t)i * r;
         float s = 0;
         for (int j = 0; j < r; j++)
            s += br[j] * ut[j];
         yt[i] += s;
      }
   }
}

/* a chunk's tokens 1..T: add [T, oc] = the side path of rows 1..T of the residual x [T+1, D] (normalized here like
 * jbg_norm_quant does for the NPU's input) */
static void
lora_rows(const struct lora *lo, int l, const float *x, int T, int D, float eps, float *add, int oc)
{
#pragma omp parallel
   {
      float *xn = malloc((size_t)D * sizeof(float));
#pragma omp for schedule(static)
      for (int t = 1; t <= T; t++) {
         float *y = add + (size_t)(t - 1) * oc;
         memset(y, 0, (size_t)oc * sizeof(float));
         rms_row(x + (size_t)t * D, xn, D, eps);
         lora_row(lo, l, xn, y, D);
      }
      free(xn);
   }
}

/* --lora-check: the side path on the file's test input against the exported full rotated delta, every layer */
static int
lora_check(struct lora *lo, int L, int D, int oc)
{
   const float *x = need(&lo->f, "check.x", 0);
   float *y = malloc((size_t)oc * sizeof(float));
   double worst = 0;
   char nm[48];
   for (int l = 0; l < L; l++) {
      snprintf(nm, sizeof(nm), "check.y.%d", l);
      const float *ref = need(&lo->f, nm, 0);
      memset(y, 0, (size_t)oc * sizeof(float));
      lora_row(lo, l, x, y, D);
      double mx = 0, md = 0;
      for (int i = 0; i < oc; i++) {
         mx = fabs(ref[i]) > mx ? fabs(ref[i]) : mx;
         md = fabs(y[i] - ref[i]) > md ? fabs(y[i] - ref[i]) : md;
      }
      double rel = md / (mx > 0 ? mx : 1);
      worst = rel > worst ? rel : worst;
      if (l == 0 || l == L - 1 || rel > 1e-4)
         printf("lora-check: layer %2d: max |delta| %.4g, max |C - exported| %.3g (rel %.2e)\n", l, mx, md, rel);
   }
   free(y);
   printf("lora-check %s: %s, worst rel error %.2e over %d layers\n", lo->name, worst < 1e-4 ? "PASS" : "FAIL", worst,
          L);
   return worst < 1e-4 ? 0 : 1;
}

/* ---- topic probe (2026-12-03; see the header) ---- */
#define PROBE_HEADS 3
#define PROBE_SPANS 24
static const char *probe_heads[PROBE_HEADS] = {"source", "subject", "support"};
struct probe {
   char name[64];
   int layer, hid;
   const float *w1[PROBE_HEADS], *b1[PROBE_HEADS], *w2[PROBE_HEADS], *b2[PROBE_HEADS];
   struct jba f;
};
static struct probe *probe;                       /* --probe FILE (NULL: none) */

static const float *
probe_rec(struct probe *p, const char *head, const char *what, size_t n, const char *path)
{
   char nm[48];
   snprintf(nm, sizeof(nm), "%s%s%s", head, head[0] ? "." : "", what);
   struct rec *r = find(&p->f, nm);
   if (!r || r->dtype != 0 || r->nbytes != n * sizeof(float)) {
      fprintf(stderr, "%s: record %s missing or not %zu floats\n", path, nm, n);
      return NULL;
   }
   return need(&p->f, nm, 0);
}

static struct probe *
probe_load(const char *path, int L, int D)
{
   struct probe *p = calloc(1, sizeof(*p));
   if (!p || !read_jba(path, &p->f))
      return NULL;
   struct rec *c = find(&p->f, "cfg");
   const int32_t *cfg = c && c->dtype == 2 && c->nbytes == 4 * sizeof(int32_t) ? need(&p->f, "cfg", 2) : NULL;
   if (!cfg || cfg[0] < 1 || cfg[0] >= L || cfg[1] != D || cfg[2] < 1 || cfg[3] != PROBE_HEADS) {
      fprintf(stderr, "%s: not a probe for this model (needs layer 1..%d, D %d, %d heads)\n", path, L - 1, D,
              PROBE_HEADS);
      return NULL;
   }
   p->layer = cfg[0];
   p->hid = cfg[2];
   for (int h = 0; h < PROBE_HEADS; h++)
      if (!(p->w1[h] = probe_rec(p, probe_heads[h], "w1", (size_t)p->hid * D, path)) ||
          !(p->b1[h] = probe_rec(p, probe_heads[h], "b1", p->hid, path)) ||
          !(p->w2[h] = probe_rec(p, probe_heads[h], "w2", p->hid, path)) ||
          !(p->b2[h] = probe_rec(p, probe_heads[h], "b2", 1, path)))
         return NULL;
   const char *base = strrchr(path, '/');
   snprintf(p->name, sizeof(p->name), "%s", base ? base + 1 : path);
   return p;
}

/* --probe-log FILE (2026-12-03; see the header): one record per scored span */
struct probe_log_hdr {                             /* 96 bytes, then v [dim] floats */
   char magic[4];                                  /* "JBPL" */
   uint32_t version;                               /* 1 */
   uint32_t dim;                                   /* D */
   int32_t layer;                                  /* the probe's layer: v = mean of x / rms(x) entering it */
   int32_t a, b;                                   /* positions a..b-1 of the connection's slot */
   int32_t span;                                   /* the span's index in its SCORE line */
   uint32_t seq;                                   /* records written by this engine run, from 0 */
   double t_ms;                                    /* CLOCK_MONOTONIC ms when written (no wall clock: no RTC) */
   float score[PROBE_HEADS];                       /* the heads' logits on v (SCORES prints them %.4f) */
   uint32_t ndec;                                  /* positions of a..b-1 whose state came from CPU decode steps
                                                    * (the rest: chunks, on --npu the NPU) */
   uint32_t gen;                                   /* GEN requests this engine run had taken when it answered */
   uint32_t reserved;
   char tag[32];                                   /* the SCORE tag (at most 31 characters), NUL-padded */
};
_Static_assert(sizeof(struct probe_log_hdr) == 96, "probe log header: 96 bytes");
static int probe_log_fd = -1;                      /* --probe-log FILE (-1: none, or stopped) */
static const char *probe_log_path;
static uint64_t probe_log_bytes, probe_log_max;    /* the file's size; --probe-log-max-gb */
static uint32_t probe_log_seq, serve_gens;         /* records written; GEN requests taken (--serve) */

static int
probe_log_open(const char *path, double max_gb, int D)
{
   struct stat st;
   int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
   if (fd < 0 || fstat(fd, &st)) {
      fprintf(stderr, "--probe-log %s: %s\n", path, strerror(errno));
      return -1;
   }
   probe_log_fd = fd;
   probe_log_path = path;
   probe_log_bytes = (uint64_t)st.st_size;
   probe_log_max = (uint64_t)(max_gb * 1e9);
   printf("probe-log: %s, %.1f MB so far, limit %.1f GB, %zu bytes per span\n", path, st.st_size / 1e6, max_gb,
          sizeof(struct probe_log_hdr) + (size_t)D * sizeof(float));
   return 0;
}

static void
probe_log_stop(const char *why)
{
   fprintf(stderr, "probe-log: %s: %s; no more records (SCORES go on)\n", probe_log_path, why);
   close(probe_log_fd);
   probe_log_fd = -1;
}

static void
probe_log_write(const char *tag, int span, int a, int b, int ndec, const float *sc, const float *v, int D)
{
   const size_t n = sizeof(struct probe_log_hdr) + (size_t)D * sizeof(float);
   if (probe_log_fd < 0)
      return;
   if (probe_log_bytes + n > probe_log_max) {
      probe_log_stop("reached its size limit");
      return;
   }
   uint8_t *buf = calloc(1, n);
   if (!buf) {
      probe_log_stop("out of memory");
      return;
   }
   struct probe_log_hdr h;
   memset(&h, 0, sizeof(h));
   memcpy(h.magic, "JBPL", 4);
   h.version = 1;
   h.dim = (uint32_t)D;
   h.layer = probe->layer;
   h.a = a;
   h.b = b;
   h.span = span;
   h.seq = probe_log_seq;
   h.t_ms = now_ms();
   h.ndec = (uint32_t)ndec;
   h.gen = serve_gens;
   memcpy(h.score, sc, sizeof(h.score));
   snprintf(h.tag, sizeof(h.tag), "%s", tag);
   memcpy(buf, &h, sizeof(h));
   memcpy(buf + sizeof(h), v, (size_t)D * sizeof(float));
   ssize_t w = write(probe_log_fd, buf, n);
   free(buf);
   if (w != (ssize_t)n) {
      probe_log_stop(w < 0 ? strerror(errno) : "short write");
      return;
   }
   probe_log_bytes += n;
   probe_log_seq++;
}

/* the heads on the mean state of positions a..b-1 (rows of prec: rotated x / rms(x)) -> out[PROBE_HEADS] (logits);
 * -1 when a position has no state. vout (NULL: not wanted): the mean state in the model's basis, the heads' input */
static int
probe_score(const struct probe *p, int D, const float *Q, const float *prec, const uint8_t *pval, int a, int b,
            float *out, float *vout)
{
   double *acc = calloc(D, sizeof(double));
   float *v = malloc((size_t)D * sizeof(float));
   int rc = 0;
   for (int t = a; t < b && !rc; t++) {
      if (!pval[t]) {
         rc = -1;
         break;
      }
      const float *r = prec + (size_t)t * D;
      for (int d = 0; d < D; d++)
         acc[d] += r[d];
   }
   if (!rc) {
      for (int d = 0; d < D; d++)
         v[d] = (float)(acc[d] / (b - a));
      jbg_fwht(v, 1, D, D, Q, 1);                 /* Q back: the model's own basis (the mean commutes with it) */
      if (vout)                                   /* --probe-log */
         memcpy(vout, v, (size_t)D * sizeof(float));
      for (int h = 0; h < PROBE_HEADS; h++) {
         double s = p->b2[h][0];
         for (int j = 0; j < p->hid; j++) {
            float z = p->b1[h][j] + dot_f32(p->w1[h] + (size_t)j * D, v, D);
            s += (double)p->w2[h][j] * (0.5f * z * (1.0f + erff(z * 0.70710678f)));   /* exact GELU */
         }
         out[h] = (float)s;
      }
   }
   free(acc);
   free(v);
   return rc;
}

/* --probe-check: the file's test state (the model's basis), rotated forward like the engine's rows, through
 * probe_score, against numpy's scores */
static int
probe_check(struct probe *p, int D, const float *Q)
{
   const float *x = probe_rec(p, "", "check.x", D, "probe"), *y = probe_rec(p, "", "check.y", PROBE_HEADS, "probe");
   if (!x || !y)
      return 1;
   float *rows = malloc((size_t)2 * D * sizeof(float)), out[PROBE_HEADS];
   uint8_t val[2] = {1, 1};
   memcpy(rows, x, (size_t)D * sizeof(float));
   memcpy(rows + D, x, (size_t)D * sizeof(float));
   jbg_fwht(rows, 2, D, D, Q, 0);
   float *lv = probe_log_fd >= 0 ? malloc((size_t)D * sizeof(float)) : NULL;   /* --probe-log: a format test */
   probe_score(p, D, Q, rows, val, 0, 2, out, lv);
   if (lv) {
      probe_log_write("probe-check", 0, 0, 2, 0, out, lv, D);
      printf("probe-log: %u record(s) written\n", probe_log_seq);
      free(lv);
   }
   double worst = 0;
   for (int h = 0; h < PROBE_HEADS; h++) {
      double e = fabs(out[h] - y[h]) / fmax(1.0, fabs(y[h]));
      worst = e > worst ? e : worst;
      printf("probe-check: %-8s C %.5f numpy %.5f\n", probe_heads[h], out[h], y[h]);
   }
   free(rows);
   printf("probe-check %s: %s, worst rel error %.2e\n", p->name, worst < 1e-3 ? "PASS" : "FAIL", worst);
   return worst < 1e-3 ? 0 : 1;
}

/* JB_HEAD8=1 (2026-11-24): the tied head from an int8 copy of the table (per-row scales), for the chunk's logits and
 * decode's; the bf16 table's pages are then dropped, so the 1.7B's head streams 101 MB of anonymous memory per token
 * instead of 201 MB of file pages that memory pressure evicts (CHAT-1p7b: 3 s per token at MemAvailable ~650 MB) */
static int8_t *head_e8;
static float *head_sv;
static int16_t *head_xq;

static void
head_logits(const float *xf, int nl, int D, const uint16_t *embed, int V, float *lg)
{
   if (!head_e8) {
      jbg_head_bf16(xf, nl, D, embed, V, lg);
      return;
   }
   for (int i = 0; i < nl; i++)
      jbg_head_i8(xf + (size_t)i * D, D, head_e8, head_sv, V, lg + (size_t)i * V, head_xq);
}

#define KVF_Q 2                                   /* struct bufs.kv16: the k6v4 cache (JB_KVQ=1) */
#define KVQ_ESZ 0x0604                            /* its SAVE / LOAD header "esz" (keys 6 bits, values 4) */

/* bytes per cached position and KV head, side 0 keys / 1 values */
static size_t
kv_rowb(int fmt, int side, int hd)
{
   return fmt == KVF_Q ? (side ? KVQ_VROW : KVQ_KROW) : (size_t)hd * (fmt ? 2 : 4);
}

/* layer l's base in the decode cache, side 0 keys / 1 values */
static void *
kv_layer(const struct bufs *b, int side, int l, int KV, int hd)
{
   return (char *)(side ? b->vc : b->kc) + (size_t)l * b->cap * KV * kv_rowb(b->kv16, side, hd);
}

/* k6v4: layer l's window ring base (NULL: no window) */
static uint16_t *
kv_ring(const struct bufs *b, int side, int l, int KV, int hd)
{
   return b->W ? (side ? b->rv : b->rk) + (size_t)l * KV * b->W * hd : NULL;
}

/* k6v4: layer l's window tags [W] (NULL: no window) */
static int32_t *
kv_rpos(const struct bufs *b, int l)
{
   return b->W ? b->rpos + (size_t)l * b->W : NULL;
}

static struct jbg_kvq_layer
kvq_view(const struct bufs *b, int l, int KV, int hd)
{
   struct jbg_kvq_layer ql = {kv_layer(b, 0, l, KV, hd), kv_layer(b, 1, l, KV, hd), kv_ring(b, 0, l, KV, hd),
                              kv_ring(b, 1, l, KV, hd), kv_rpos(b, l), b->W, l};
   return ql;
}

/* one cached row (position pos, KV head kh) as floats, any format */
static void
kv_row_f(const struct bufs *b, int side, int l, int pos, int kh, int KV, int hd, float *dst)
{
   if (b->kv16 == KVF_Q) {
      struct jbg_kvq_layer ql = kvq_view(b, l, KV, hd);
      jbg_kvq_row(&ql, b->cap, kh, pos, side, hd, dst);
      return;
   }
   const void *base = kv_layer(b, side, l, KV, hd);
   size_t o = ((size_t)kh * b->cap + pos) * hd;
   for (int i = 0; i < hd; i++)
      dst[i] = b->kv16 ? (float)((const __fp16 *)base)[o + i] : ((const float *)base)[o + i];
}

/* one cached value (checks) */
static float
kv_get(const struct bufs *b, int side, int l, int pos, int kh, int i, int KV, int hd)
{
   float r[256];
   kv_row_f(b, side, l, pos, kh, KV, hd, r);
   return r[i];
}

/* rows pos0 .. pos0+n-1 of a cache layer (base) -> dst [n, KV, hd] float: jbg_kv_store's inverse */
static void
kv_load(const struct bufs *b, const void *base, int pos0, int n, int KV, int hd, float *dst)
{
   if (b->kv16 == KVF_Q) {                        /* k6v4: unused path; the rows have no single base */
      fprintf(stderr, "kv_load: not for the k6v4 cache\n");
      abort();
   }
#pragma omp parallel for schedule(static) collapse(2)
   for (int h = 0; h < KV; h++)
      for (int t = 0; t < n; t++) {
         size_t o = ((size_t)h * b->cap + pos0 + t) * hd;
         float *d = dst + ((size_t)t * KV + h) * hd;
         if (!b->kv16) {
            memcpy(d, (const float *)base + o, (size_t)hd * sizeof(float));
            continue;
         }
         const __fp16 *src = (const __fp16 *)base + o;
         int i = 0;
         for (; i + 4 <= hd; i += 4)
            vst1q_f32(d + i, vcvt_f32_f16(vld1_f16((const float16_t *)(src + i))));
         for (; i < hd; i++)
            d[i] = (float)src[i];
      }
}

/* ---- one chunk's state (2026-12-01): chunk() runs it straight through; chunk_pair() interleaves two of them, so the
 * CPU glue of one chunk runs while the NPU computes the other's step (the PS3 / Cell SPE double-buffering idea) ---- */
struct strm {
   struct bufs *b;
   struct jba *pr;                /* position 0's K / V (p0 = 0 only; NULL: from the cache) */
   const int32_t *ids;
   int nl, r0, p0;
   const char *dump;
   double *tp;                    /* [8]: embed, norm+quant, qkv+rope, attention, quantize, scatter, ffn, head (ms) */
   const int8_t *lv[64];          /* the outputs of the stream's last step (chunk(): the step's lv; pair: in ob) */
   int flip;
   int8_t *ob;                    /* chunk_pair: this stream's copy of its last step's outputs */
   struct pipe_fence_handle *fence;
   double t_sub, t_wait, t_ro, t_inv;   /* chunk_pair: submit time; ms waiting for the NPU, copying out, submitting */
};

/* tokens ids[1..T] (position 0's K / V from the prompt file pr, or with pr NULL from the decode cache: --serve);
 * logits of nl tokens from row r0 (r0 <= 0: the last nl) into b->lg; tp[8] +=
 * embed, norm+quant, qkv+rope, attention, quantize, scatter, ffn, head (ms); returns 0 or a step's error.
 * p0 > 0 (offset chunk, needs the cache, pr NULL): rows 1..T are positions p0+1..p0+T, ids[j] = the token at p0+j,
 * keys / values 0..p0 come from the cache (b->kk / b->vv need p0+T+1 rows), and rows p0+1.. are stored back.
 * seg(i) is the glue between step i-1 (its outputs in st->lv / st->flip) and step i: i = 0 the embeddings and layer 0's
 * first norm, i = 4L the last residual and the head. The 2026-11-26 chunk() split at its steps: same operations, same
 * order, so chunk() is bit-identical to it (2026-12-01). */
static void
seg(const struct model *m, struct strm *st, int i)
{
   const int L = m->L, D = m->D, H = m->H, KV = m->KV, hd = m->hd, I = m->I, V = m->V, T = m->T;
   const int qpow2 = m->qpow2, bdown = m->bdown, p0 = st->p0;
   const float eps = m->eps, *Q = m->Q, *Hs = m->Hs, *normw = m->normw;
   const uint16_t *embed = m->embed;
   const double *inv_freq = m->inv_freq;
   const int32_t *rope = m->rope, *ids = st->ids;
   struct step *steps = m->steps;
   struct bufs *b = st->b;
   float *x = b->x, *a0 = b->a0, *q = b->q, *kk = b->kk, *vv = b->vv, *att = b->att;
   int8_t *in = b->in;
   double *tp = st->tp, t;

   if (i == 0) {
      double t0 = now_ms();
      /* embeddings of tokens 1..T (bf16 -> fp32), the residual rotation Q */
      for (int r = 0; r < T; r++) {
         float *row = x + (size_t)(1 + r) * D;
         const uint16_t *e = embed + (size_t)ids[1 + r] * D;
         for (int d = 0; d < D; d++) {
            uint32_t u = (uint32_t)e[d] << 16;
            memcpy(&row[d], &u, 4);
         }
      }
      if (qpow2) {
         jbg_fwht(x + D, T, D, D, Q, 0);
      } else {
#pragma omp parallel
         {
            float *tmp = malloc((size_t)D * sizeof(float));
#pragma omp for schedule(dynamic)
            for (int r = 0; r < T; r++) {         /* x @ Q (dense): y[j] = sum_i x[i] Q[i][j] */
               float *row = x + (size_t)(1 + r) * D;
               for (int j = 0; j < D; j++)
                  tmp[j] = 0;
               for (int ii = 0; ii < D; ii++) {
                  float xi = row[ii];
                  const float *qr = Q + (size_t)ii * D;
                  for (int j = 0; j < D; j++)
                     tmp[j] += xi * qr[j];
               }
               memcpy(row, tmp, D * sizeof(float));
            }
            free(tmp);
         }
      }
      tp[0] += now_ms() - t0;
      t = now_ms();
      jbg_norm_quant(x, T, D, eps, steps[0].sx, steps[0].zx, in, a0);
      tp[1] += now_ms() - t;
      return;
   }

   const int l = (i - 1) / 4;
   struct step *Sq = &steps[4 * l], *So = &steps[4 * l + 1], *Sg = &steps[4 * l + 2], *Sd = &steps[4 * l + 3];
   char nm[32];
   switch ((i - 1) % 4) {
   case 0:                                       /* after qkv: RoPE, attention, o's input */
      t = now_ms();
      const float *ladd = NULL;
      if (b->lora) {                              /* the LoRA side path: x is still this layer's input here */
         const int oc = (H + 2 * KV) * hd;
         if (!b->ladd && !(b->ladd = malloc((size_t)T * oc * sizeof(float)))) {
            fprintf(stderr, "lora: out of memory\n");
            exit(2);
         }
         lora_rows(b->lora, l, x, T, D, eps, b->ladd, oc);
         ladd = b->ladd;
      }
      jbg_qkv_rope_add(Sq->nj, st->lv, Sq->ts, Sq->js, Sq->n, Sq->rows, Sq->sy, Sq->zy, T, H, KV, hd, p0, inv_freq,
                       rope[l], q, kk + (size_t)p0 * KV * hd, vv + (size_t)p0 * KV * hd, st->flip, ladd);   /* rows p0+1..p0+T */
      if (p0 > 0) {
         /* offset chunk: the cached prefix 0..p0 is read by the attention straight from the cache (2026-12-02: was
          * widened into kk / vv first by kv_load, a separate pass over the whole history every layer) */
      } else if (st->pr) {
         snprintf(nm, sizeof(nm), "k0.%d", l);
         memcpy(kk, need(st->pr, nm, 0), (size_t)KV * hd * sizeof(float));
         snprintf(nm, sizeof(nm), "v0.%d", l);
         memcpy(vv, need(st->pr, nm, 0), (size_t)KV * hd * sizeof(float));
      } else {
         for (int kh = 0; kh < KV; kh++) {
            kv_row_f(b, 0, l, 0, kh, KV, hd, kk + (size_t)kh * hd);
            kv_row_f(b, 1, l, 0, kh, KV, hd, vv + (size_t)kh * hd);
         }
      }
      tp[2] += now_ms() - t;
      t = now_ms();
      /* queries p0+1..p0+T over keys 0..p0+T (p0 = 0: 1..T over 0..T) */
      struct jbg_kvq_layer ql;
      const void *ckc = NULL, *cvc = NULL;
      if (p0 > 0 && b->kv16 == KVF_Q) {
         ql = kvq_view(b, l, KV, hd);
         ckc = &ql;
      } else if (p0 > 0) {
         ckc = kv_layer(b, 0, l, KV, hd);
         cvc = kv_layer(b, 1, l, KV, hd);
      }
      jbg_attention_c(q + (size_t)H * hd, kk, vv, att, T, p0 + T + 1, p0 + 1, H, KV, hd, ckc, cvc, b->cap, b->kv16,
                      p0 > 0 ? p0 + 1 : 0);
      if (b->kc) {                                /* this layer's new keys / values into the decode cache (p0 = 0: rows
                                                   * 0..T, as before; offset: p0+1..p0+T) */
         int s0 = p0 > 0 ? p0 + 1 : 0;
         if (b->kv16 == KVF_Q) {                  /* k6v4: rows past the last logits row are padding (serve: past
                                                   * the prompt), kept out of the window */
            int last = st->r0 > 0 ? st->r0 + st->nl - 1 : T, n = p0 + T + 1 - s0, nreal = p0 + last + 1 - s0;
            jbg_kvq_store(kv_layer(b, 0, l, KV, hd), kv_ring(b, 0, l, KV, hd), kv_rpos(b, l), b->W,
                          kk + (size_t)s0 * KV * hd, s0, n, nreal < n ? nreal : n, KV, hd, b->cap, l, 0);
            jbg_kvq_store(kv_layer(b, 1, l, KV, hd), kv_ring(b, 1, l, KV, hd), kv_rpos(b, l), b->W,
                          vv + (size_t)s0 * KV * hd, s0, n, nreal < n ? nreal : n, KV, hd, b->cap, l, 1);
         } else {
            jbg_kv_store(kv_layer(b, 0, l, KV, hd), kk + (size_t)s0 * KV * hd, s0, p0 + T + 1 - s0, KV, hd, b->cap,
                         b->kv16);
            jbg_kv_store(kv_layer(b, 1, l, KV, hd), vv + (size_t)s0 * KV * hd, s0, p0 + T + 1 - s0, KV, hd, b->cap,
                         b->kv16);
         }
      }
      tp[3] += now_ms() - t;
      t = now_ms();
      jbg_quant_planar(att, T, H * hd, So->sx, So->zx, in);
      tp[4] += now_ms() - t;
      return;
   case 1:                                       /* after o: residual, gateup's input */
      t = now_ms();
      jbg_scatter_jobs_x(So->nj, st->lv, So->ts, So->js, So->n, So->rows, So->sy, So->zy, x + D, T, D, 1, st->flip);
      tp[5] += now_ms() - t;
      t = now_ms();
      jbg_norm_quant(x, T, D, eps, Sg->sx, Sg->zx, in, a0);
      tp[1] += now_ms() - t;
      return;
   case 2:                                       /* after gateup: SiLU x up, FWHT, down's input */
      t = now_ms();
      jbg_ffn_fused_x(Sg->nj, st->lv, Sg->ts, Sg->js, Sg->n, Sg->rows, Sg->sy, Sg->zy, T, I, Hs, bdown, Sd->sx, Sd->zx,
                      in, st->flip);
      tp[6] += now_ms() - t;
      return;
   }
   /* after down: residual; then the next layer's qkv input, or after the last layer the head */
   t = now_ms();
   jbg_scatter_jobs_x(Sd->nj, st->lv, Sd->ts, Sd->js, Sd->n, Sd->rows, Sd->sy, Sd->zy, x + D, T, D, 1, st->flip);
   tp[5] += now_ms() - t;
   if (b->prec && probe && l == probe->layer - 1) {   /* --probe: the state entering layer `layer`, positions p0+1.. */
      jbg_rmsnorm(x + D, NULL, b->prec + (size_t)(p0 + 1) * D, T, D, eps);
      memset(b->pval + p0 + 1, 1, T);
   }
   if (st->dump) {
      char path[512];
      snprintf(path, sizeof(path), "%.400s/x.%d.f32", st->dump, l);
      write_f32(path, x, (size_t)(T + 1) * D);
   }
   if (l + 1 < L) {
      t = now_ms();
      jbg_norm_quant(x, T, D, eps, steps[4 * (l + 1)].sx, steps[4 * (l + 1)].zx, in, a0);
      tp[1] += now_ms() - t;
      return;
   }

   /* final: Q back, RMSNorm with the weight, the tied head (bf16 embeddings) for the last token or all of them */
   const int nl = st->nl, r0 = st->r0;
   t = now_ms();
   float *xf = b->xf;
   memcpy(xf, x + (size_t)(r0 > 0 ? r0 : T + 1 - nl) * D, (size_t)nl * D * sizeof(float));
   if (qpow2) {
      jbg_fwht(xf, nl, D, D, Q, 1);
   } else {
      float *tmp = malloc((size_t)D * sizeof(float));
      for (int r = 0; r < nl; r++) {              /* x @ Q.T: y[j] = sum_i x[i] Q[j][i] */
         float *row = xf + (size_t)r * D;
         for (int j = 0; j < D; j++)
            tmp[j] = dot_f32(row, Q + (size_t)j * D, D);
         memcpy(row, tmp, D * sizeof(float));
      }
      free(tmp);
   }
   jbg_rmsnorm(xf, normw, xf, nl, D, eps);
   float *lg = b->lg;
   head_logits(xf, nl, D, embed, V, lg);         /* bf16 rows widened in registers (2026-11-24: was a scalar
                                                   * widening loop, 0.9 GB/s); bit-identical to dot_f32 */
   tp[7] += now_ms() - t;
}

static int
chunk(struct ctx *c, const struct model *m, struct bufs *b, struct jba *pr, const int32_t *ids, int nl, int r0,
      int p0, const char *dump, double tp[8])
{
   struct strm st = {.b = b, .pr = pr, .ids = ids, .nl = nl, .r0 = r0, .p0 = p0, .dump = dump, .tp = tp};
   const int n = 4 * m->L;
   for (int i = 0;; i++) {
      seg(m, &st, i);
      if (i == n)
         return 0;
      struct step *S = &m->steps[i];
      if (run_step(c, S, b->in))
         return 3;
      memcpy(st.lv, S->lv, sizeof(st.lv));
      st.flip = S->flip;
   }
}

/* chunk_pair's halves of run_step. A stream's outputs are copied into its own buffer (ob): the other stream runs the
 * same step right after it, into the same NPU buffers, so they can't be read in place (no zero-copy read-out here). */
static void
strm_outs(const struct ctx *c, const struct step *S, const struct strm *st, int8_t **o)
{
   size_t off = 0;
   for (int j = 0; j < S->nj; j++) {
      o[j] = st->ob + off;
      off += (size_t)S->n[j] * c->T;
   }
}

static int
step_submit(struct ctx *c, struct step *S, struct strm *st)
{
   st->t_sub = now_ms();
   if (c->ref) {                                  /* CPU reference: computed right here, into the stream's buffer */
      int8_t *o8[64];
      strm_outs(c, S, st, o8);
      ref_step(S, st->b->in, c->T, o8);
      S->t_npu += now_ms() - st->t_sub;
      return 0;
   }
   struct pack *k = S->k;
   if ((int)k->n_out != S->nj) {
      fprintf(stderr, "%s: %u outputs for %d jobs: no paired chunks\n", k->name, k->n_out, S->nj);
      return 3;
   }
   void *in_buf = st->b->in;
   c->pc->ml_subgraph_invoke(c->pc, k->sg, 1, &k->in_idx, &in_buf, &k->in_signed);
   st->fence = NULL;
   c->pc->flush(c->pc, &st->fence, 0);
   st->t_inv += now_ms() - st->t_sub;
   return 0;
}

static int
step_finish(struct ctx *c, struct step *S, struct strm *st)
{
   int8_t *o8[64];
   strm_outs(c, S, st, o8);
   for (int j = 0; j < S->nj; j++)
      st->lv[j] = o8[j];
   st->flip = 0;
   if (c->ref)
      return 0;
   struct pack *k = S->k;
   double a = now_ms();
   bool done;
   while (!(done = c->ps->fence_finish(c->ps, NULL, st->fence, 0)) && now_ms() - a < 3000)
      ;
   c->ps->fence_reference(c->ps, &st->fence, NULL);
   if (!done) {
      fprintf(stderr, "%s: fence wait timed out (3 s)\n", k->name);
      return 3;
   }
   double b = now_ms();
   st->t_wait += b - a;
   if (c->fill && offline_fill(c, S, st->b->in))
      return 3;
   double r = now_ms();
   c->pc->ml_subgraph_read_output(c->pc, k->sg, k->n_out, k->out_idx, (void **)o8, k->out_signed);
   st->t_ro += now_ms() - r;
   S->t_npu += b - st->t_sub;                     /* submit -> seen done (includes the other stream's glue) */
   S->t_ro += now_ms() - r;
   return 0;
}

/* two chunks interleaved step by step (2026-12-01, the PS3 / Cell double-buffering idea): A (p0) and B (p0 + T: its
 * attention reads A's keys / values of the same layer from the cache, stored by A's glue, which always runs first).
 * The NPU runs A's step i, then B's step i, then A's step i+1, ...; while it runs one stream's step, the CPU does the
 * other stream's glue. Each stream sees the same steps, arithmetic and order as chunk(): logits and cache rows are
 * bit-identical to chunk(A) then chunk(B) (--pair-test). Needs the cache; A and B have their own bufs (shared kc / vc). */
static int
chunk_pair(struct ctx *c, const struct model *m, struct strm *A, struct strm *B)
{
   const int n = 4 * m->L;
   if (!A->b->kc || A->b->kc != B->b->kc || A->b->vc != B->b->vc || B->p0 != A->p0 + m->T || !A->ob || !B->ob ||
       A->b->cap < B->p0 + m->T + 1) {
      fprintf(stderr, "chunk_pair: needs a shared cache of >= %d positions, B at A's p0 + %d, and both read-out buffers\n",
              B->p0 + m->T + 1, m->T);
      return 2;
   }
   seg(m, A, 0);
   if (step_submit(c, &m->steps[0], A))
      return 3;
   seg(m, B, 0);                                  /* B's embeddings while the NPU runs A's first step */
   for (int i = 0; i < n; i++) {
      if (step_finish(c, &m->steps[i], A) || step_submit(c, &m->steps[i], B))
         return 3;
      seg(m, A, i + 1);                           /* A's glue while the NPU runs B's step i */
      if (step_finish(c, &m->steps[i], B))
         return 3;
      if (i + 1 < n && step_submit(c, &m->steps[i + 1], A))
         return 3;
      seg(m, B, i + 1);                           /* B's glue while the NPU runs A's step i+1 */
   }
   return 0;
}

/* chunk_pair's second stream (B): its own activations, the shared cache (kc / vc / cap / kv16 set per use), and one
 * read-out buffer per stream (the largest step's outputs). --pair-test and --serve --pair. */
struct pairing {
   struct bufs b;
   int8_t *oa, *ob;
};

static struct pairing *
pairing_new(const struct model *m, int nl, int kvrows)
{
   const int D = m->D, H = m->H, KV = m->KV, hd = m->hd, I = m->I, T = m->T;
   struct pairing *pg = calloc(1, sizeof(*pg));
   size_t maxout = 0;
   for (int p = 0; p < 4 * m->L; p++) {
      size_t sz = 0;
      for (int j = 0; j < m->steps[p].nj; j++)
         sz += (size_t)m->steps[p].n[j] * T;
      maxout = sz > maxout ? sz : maxout;
   }
   if (!pg)
      return NULL;
   pg->b.x = calloc((size_t)(T + 1) * D, sizeof(float));
   pg->b.a0 = malloc((size_t)(I > D ? I : D) * sizeof(float));
   pg->b.q = malloc((size_t)(T + 1) * H * hd * sizeof(float));
   pg->b.kk = malloc((size_t)kvrows * KV * hd * sizeof(float));
   pg->b.vv = malloc((size_t)kvrows * KV * hd * sizeof(float));
   pg->b.att = malloc((size_t)T * H * hd * sizeof(float));
   pg->b.xf = malloc((size_t)nl * D * sizeof(float));
   pg->b.lg = malloc((size_t)nl * m->V * sizeof(float));
   pg->b.in = malloc((size_t)(I > D ? I : D) * T);
   pg->oa = malloc(maxout);
   pg->ob = malloc(maxout);
   if (!pg->b.x || !pg->b.a0 || !pg->b.q || !pg->b.kk || !pg->b.vv || !pg->b.att || !pg->b.xf || !pg->b.lg ||
       !pg->b.in || !pg->oa || !pg->ob)
      return NULL;
   printf("pairing: second chunk's buffers %.1f MB, read-out buffers 2 x %.1f MB\n",
          ((double)(T + 1) * D * 4 + (double)(I > D ? I : D) * 4 + (double)(T + 1) * H * hd * 4 +
           2.0 * kvrows * KV * hd * 4 + (double)T * H * hd * 4 + (double)nl * D * 4 + (double)nl * m->V * 4 +
           (double)(I > D ? I : D) * T) / 1e6, maxout / 1e6);
   return pg;
}

/* the cache B shares with A (the current slot's) */
static void
pairing_share(struct pairing *pg, const struct bufs *a)
{
   pg->b.kc = a->kc;
   pg->b.vc = a->vc;
   pg->b.cap = a->cap;
   pg->b.kv16 = a->kv16;
   pg->b.rk = a->rk;                              /* k6v4: the same window */
   pg->b.rv = a->rv;
   pg->b.rpos = a->rpos;
   pg->b.W = a->W;
   pg->b.lora = a->lora;
   pg->b.prec = a->prec;                          /* --probe: B's rows go to the same slot's states */
   pg->b.pval = a->pval;
}

static struct pairing *serve_pairing;           /* --serve --pair: chunk_pair for two chunks in a row */

/* --pair-test helpers: poison / hash the cache rows pos0 .. pos0+n-1 of every layer (keys and values) */
static uint64_t
fnv64(const void *p, size_t nbytes)
{
   const uint8_t *b = p;
   uint64_t h = 1469598103934665603ULL;
   for (size_t i = 0; i < nbytes; i++)
      h = (h ^ b[i]) * 1099511628211ULL;
   return h;
}

static uint64_t
kv_rows(const struct bufs *b, int L, int KV, int hd, int pos0, int n, int poison)
{
   uint64_t h = 0;
   if (poison && b->kv16 == KVF_Q && b->W)        /* k6v4: the window must not answer for poisoned rows either */
      for (int l = 0; l < L; l++)
         for (int p = pos0; p < pos0 + n; p++)
            if (kv_rpos(b, l)[p % b->W] == p)
               kv_rpos(b, l)[p % b->W] = -1;
   for (int c = 0; c < 2; c++)
      for (int l = 0; l < L; l++)
         for (int kh = 0; kh < KV; kh++) {
            size_t es = kv_rowb(b->kv16, c, hd), len = (size_t)n * es;
            char *r = (char *)kv_layer(b, c, l, KV, hd) + ((size_t)kh * b->cap + pos0) * es;
            if (poison)
               memset(r, 0x7f, len);              /* fp32 3.4e38 / fp16 NaN: garbage attention if read */
            else
               h = h * 31 + fnv64(r, len);
         }
   return h;
}

/* ---- decode (2026-11-24): one token on the CPU, the float path of export_aux.py's position 0 (int8 weights x the
 * job's weight scale, float activations: no 8-bit activations), with the KV cache; the weights must be kept ---- */
struct dbufs {
   float *x, *a, *y, *q, *att, *h, *xf;
};

static struct dbufs
dbufs_new(const struct model *m)
{
   int D = m->D, I = m->I, oc = (m->H + 2 * m->KV) * m->hd;
   int big = 2 * I > oc ? 2 * I : oc;
   struct dbufs d = {
      .x = malloc(D * sizeof(float)), .a = malloc((I > D ? I : D) * sizeof(float)),
      .y = malloc(big * sizeof(float)), .q = malloc(m->H * m->hd * sizeof(float)),
      .att = malloc(m->H * m->hd * sizeof(float)), .h = malloc(I * sizeof(float)), .xf = malloc(D * sizeof(float)),
   };
   return d;
}

static double gemv_ms;                             /* decode: time in the GEMVs */
static int16_t *gemv_xq;                           /* decode, JB_DECODE_Q16=1: int16 activations (jbg_gemv_jobs_q16) */
static int gemv_coef;                              /* decode, JB_DECODE_COEF=1: from the NPU's coefficient buffers */

static void
gemv_step(const struct step *S, const float *x, float *y, int oc, int accumulate)
{
   double t = now_ms();
   if (gemv_coef)
      jbg_gemv_coef_q16(S->nj, x, S->cf, S->col, S->sw, S->rows, y, oc, accumulate, gemv_xq);
   else if (gemv_xq)
      jbg_gemv_jobs_q16(S->nj, x, S->w, S->n, S->wic, S->col, S->sw, S->rows, y, oc, accumulate, gemv_xq);
   else
      jbg_gemv_jobs(S->nj, x, S->w, S->n, S->wic, S->col, S->sw, S->rows, y, oc, accumulate);
   gemv_ms += now_ms() - t;
}

/* token id at position pos: appends its K / V to the cache (rows pos), logits into lg [V] (NULL: skip the head) */
static void
decode_step(const struct model *m, struct bufs *b, struct dbufs *d, int pos, int id, float *lg, double tp[4])
{
   const int L = m->L, D = m->D, H = m->H, KV = m->KV, hd = m->hd, I = m->I, V = m->V;
   const struct step *steps = m->steps;
   double t = now_ms(), t1;
   const uint16_t *e = m->embed + (size_t)id * D;
   for (int i = 0; i < D; i++) {
      uint32_t u = (uint32_t)e[i] << 16;
      memcpy(&d->x[i], &u, 4);
   }
   if (m->qpow2) {
      jbg_fwht(d->x, 1, D, D, m->Q, 0);
   } else {
      for (int j = 0; j < D; j++)
         d->a[j] = 0;
      for (int ii = 0; ii < D; ii++)
         for (int j = 0; j < D; j++)
            d->a[j] += d->x[ii] * m->Q[(size_t)ii * D + j];
      memcpy(d->x, d->a, D * sizeof(float));
   }
   for (int l = 0; l < L; l++) {
      const struct step *Sq = &steps[4 * l], *So = &steps[4 * l + 1], *Sg = &steps[4 * l + 2], *Sd = &steps[4 * l + 3];
      void *kc = kv_layer(b, 0, l, KV, hd), *vc = kv_layer(b, 1, l, KV, hd);
      jbg_rmsnorm(d->x, NULL, d->a, 1, D, m->eps);
      if (b->prec && probe && l == probe->layer) {   /* --probe: this position's state entering layer `layer` */
         memcpy(b->prec + (size_t)pos * D, d->a, (size_t)D * sizeof(float));
         b->pval[pos] = 2;                        /* 2: a decode step's (1: a chunk's; --probe-log counts them) */
      }
      gemv_step(Sq, d->a, d->y, (H + 2 * KV) * hd, 0);
      if (b->lora)
         lora_row(b->lora, l, d->a, d->y, D);
      memcpy(d->q, d->y, (size_t)H * hd * sizeof(float));
      if (m->rope[l]) {
         jbg_rope(d->q, 1, H, hd, pos, m->inv_freq);
         jbg_rope(d->y + (size_t)H * hd, 1, KV, hd, pos, m->inv_freq);
      }
      if (b->kv16 == KVF_Q) {
         jbg_kvq_store(kc, kv_ring(b, 0, l, KV, hd), kv_rpos(b, l), b->W, d->y + (size_t)H * hd, pos, 1, 1, KV, hd,
                       b->cap, l, 0);
         jbg_kvq_store(vc, kv_ring(b, 1, l, KV, hd), kv_rpos(b, l), b->W, d->y + (size_t)(H + KV) * hd, pos, 1, 1, KV,
                       hd, b->cap, l, 1);
      } else {
         jbg_kv_store(kc, d->y + (size_t)H * hd, pos, 1, KV, hd, b->cap, b->kv16);
         jbg_kv_store(vc, d->y + (size_t)(H + KV) * hd, pos, 1, KV, hd, b->cap, b->kv16);
      }
      t1 = now_ms(); tp[0] += t1 - t; t = t1;
      if (b->kv16 == KVF_Q) {
         struct jbg_kvq_layer ql = kvq_view(b, l, KV, hd);
         jbg_kvq_attn_decode(d->q, &ql, d->att, pos + 1, H, KV, b->cap);
      } else
         jbg_attn_decode_hm(d->q, kc, vc, d->att, pos + 1, H, KV, hd, b->cap, b->kv16);
      t1 = now_ms(); tp[1] += t1 - t; t = t1;
      gemv_step(So, d->att, d->x, D, 1);
      jbg_rmsnorm(d->x, NULL, d->a, 1, D, m->eps);
      gemv_step(Sg, d->a, d->y, 2 * I, 0);
      jbg_silu_mul(d->y, 1, I, d->h);
      jbg_fwht(d->h, 1, I, m->bdown, m->Hs, 0);
      gemv_step(Sd, d->h, d->x, D, 1);
      t1 = now_ms(); tp[0] += t1 - t; t = t1;
   }
   if (!lg)
      return;
   memcpy(d->xf, d->x, D * sizeof(float));
   if (m->qpow2) {
      jbg_fwht(d->xf, 1, D, D, m->Q, 1);
   } else {
      for (int j = 0; j < D; j++)
         d->a[j] = dot_f32(d->xf, m->Q + (size_t)j * D, D);
      memcpy(d->xf, d->a, D * sizeof(float));
   }
   jbg_rmsnorm(d->xf, m->normw, d->xf, 1, D, m->eps);
   head_logits(d->xf, 1, D, m->embed, V, lg);
   tp[2] += now_ms() - t;
}

static int
argmax_f32(const float *a, int n)
{
   int best = 0;
   for (int i = 1; i < n; i++)
      if (a[i] > a[best])
         best = i;
   return best;
}

/* ---- --serve (2026-11-24): the chat engine. One client at a time on a Unix socket (the Alta Chat app); the model
 * stays loaded between clients. Lines in:  GEN max_new temp top_k top_p rep_pen seed n id_0 .. id_n-1  (the whole
 * conversation as token ids; position 0 = the template's <|im_start|>), STOP (during a GEN), INFO, QUIT.
 * Lines out: READY {json}, PREFILL ms path tokens, TOK id, END reason generated decode_ms_per_token prefill_ms, ERR msg.
 * The cache keeps the K / V of the last conversation: a GEN that extends it only processes the new tokens, either on
 * the CPU (decode steps) or, if cheaper, as a fresh NPU chunk over positions 1..T (+ decode steps for the rest). ---- */
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>

static const char *status_path;                    /* --serve: SOCK.status, one line of load progress for the app */

static void
status_write(const char *fmt, ...)
{
   if (!status_path)
      return;
   char tmp[600], line[1000];                     /* the ready line carries the info JSON */
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);
   snprintf(tmp, sizeof(tmp), "%s.tmp", status_path);
   FILE *f = fopen(tmp, "w");
   if (!f)
      return;
   fprintf(f, "%s\n", line);
   fclose(f);
   rename(tmp, status_path);
}

struct conn {
   int fd;
   char buf[1 << 16];
   int n;
};

static int
conn_send(struct conn *k, const char *fmt, ...)
{
   char line[1024];
   va_list ap;
   va_start(ap, fmt);
   int len = vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);
   if (len >= (int)sizeof(line))
      len = sizeof(line) - 1;
   for (int o = 0; o < len;) {
      ssize_t w = send(k->fd, line + o, len - o, MSG_NOSIGNAL);
      if (w <= 0)
         return -1;
      o += w;
   }
   return 0;
}

/* next line (without the newline) into out; timeout_ms < 0: wait. 1 = a line, 0 = timeout, -1 = closed */
static int
conn_line(struct conn *k, char **out, int timeout_ms)
{
   static char *line;
   static size_t cap;
   for (;;) {
      char *nl = memchr(k->buf, '\n', k->n);
      if (nl) {
         size_t len = nl - k->buf;
         if (len + 1 > cap) {
            cap = len + 1;
            line = realloc(line, cap);
         }
         memcpy(line, k->buf, len);
         line[len] = 0;
         memmove(k->buf, nl + 1, k->n - len - 1);
         k->n -= len + 1;
         *out = line;
         return 1;
      }
      if (k->n == (int)sizeof(k->buf))
         return -1;                                /* a line longer than the buffer: drop the client */
      struct pollfd pf = {k->fd, POLLIN, 0};
      int r = poll(&pf, 1, timeout_ms);
      if (r == 0)
         return 0;
      if (r < 0)
         return -1;
      ssize_t got = recv(k->fd, k->buf + k->n, sizeof(k->buf) - k->n, 0);
      if (got <= 0)
         return -1;
      k->n += got;
   }
}

static uint64_t rng_s;

static double
rng_u(void)                                        /* xorshift64*, [0, 1) */
{
   rng_s ^= rng_s >> 12;
   rng_s ^= rng_s << 25;
   rng_s ^= rng_s >> 27;
   return (double)((rng_s * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}

/* next token from logits lg [V] (modified in place): repetition penalty over the last 256 ids of hist, then greedy
 * (temp <= 0) or temperature + top-k + top-p sampling */
static int
sample(float *lg, int V, const int32_t *hist, int nh, float temp, int top_k, float top_p, float rep_pen)
{
   static unsigned char *seen;
   if (!seen)
      seen = calloc(V, 1);
   if (rep_pen > 1.0f) {
      int h0 = nh > 256 ? nh - 256 : 0;
      for (int i = h0; i < nh; i++) {
         int id = hist[i];
         if (id < 0 || id >= V || seen[id])
            continue;
         seen[id] = 1;
         lg[id] = lg[id] > 0 ? lg[id] / rep_pen : lg[id] * rep_pen;
      }
      for (int i = h0; i < nh; i++)
         if (hist[i] >= 0 && hist[i] < V)
            seen[hist[i]] = 0;
   }
   if (temp <= 0)
      return argmax_f32(lg, V);
   enum { KMAX = 256 };
   int k = top_k > 0 && top_k < KMAX ? top_k : KMAX;
   int idx[KMAX], n = 0;                            /* the k largest, sorted descending */
   for (int v = 0; v < V; v++) {
      if (n == k && lg[v] <= lg[idx[n - 1]])
         continue;
      int j = n < k ? n++ : n - 1;
      while (j > 0 && lg[idx[j - 1]] < lg[v]) {
         idx[j] = idx[j - 1];
         j--;
      }
      idx[j] = v;
   }
   double pr[KMAX], sum = 0;
   for (int i = 0; i < n; i++)
      sum += pr[i] = exp((lg[idx[i]] - lg[idx[0]]) / temp);
   double acc = 0;
   int m = n;
   for (int i = 0; i < n; i++) {                    /* top-p: the smallest prefix with mass >= top_p */
      acc += pr[i] / sum;
      if (top_p > 0 && top_p < 1 && acc >= top_p) {
         m = i + 1;
         break;
      }
   }
   double tot = 0;
   for (int i = 0; i < m; i++)
      tot += pr[i];
   double r = rng_u() * tot;
   for (int i = 0; i < m; i++) {
      r -= pr[i];
      if (r <= 0)
         return idx[i];
   }
   return idx[m - 1];
}

/* one decode cache: the chat, the agent's planner, ... (--slots) */
struct slot {
   void *kc, *vc;
   uint16_t *rk, *rv;                              /* k6v4 (JB_KVQ=1): the window ring [L][KV][W][hd] (NULL: none) */
   int32_t *rpos;                                  /* k6v4: [L][W] */
   int cap, ncached;
   int32_t *cid;                                   /* the cached positions' token ids */
   const struct lora *lora;                        /* --lora FILE@k: this slot's adapter (NULL: none) */
   float *prec;                                    /* --probe: each position's state [cap, D] */
   uint8_t *pval;                                  /* prec row computed for the cached token there: 1 by a chunk,
                                                    * 2 by a decode step (0: none) */
};

/* a slot's SAVE / LOAD fingerprint: the model's, and the adapter's when the slot has one (files saved without it stay
 * valid for slots without it) */
static uint64_t
slot_fp(const struct slot *sl, uint64_t fp)
{
   return sl->lora ? fp ^ sl->lora->fp : fp;
}

/* --serve keeps its own hot memory out of swap (2026-11-29): the first whole agent session on the NPU (9 turns, three
 * other Claude sessions open) had ~100 MB of the engine swapped out: decode 290-420 ms per token vs 253, prompt chunks
 * 11-22 s vs ~2.5. Locked in the order every token reads them: the int8 head, each slot's keys + values, the offset
 * chunks' float copies. What doesn't fit under RLIMIT_MEMLOCK stays swappable and is reported; a failed mlock changes
 * nothing else. The NPU's buffers are pinned by the driver already (not counted here). JB_MLOCK=0: off. */
static double mlock_mb;

static void
lock_hot(const char *what, const void *p, size_t n, size_t *left)
{
   if (!p || !n)
      return;
   long pg = sysconf(_SC_PAGESIZE);
   uintptr_t a0 = (uintptr_t)p & ~(uintptr_t)(pg - 1);
   uintptr_t a1 = ((uintptr_t)p + n + pg - 1) & ~(uintptr_t)(pg - 1);
   size_t span = a1 - a0;
   if (span > *left) {
      printf("mlock: %s (%.1f MB) left swappable: over the memlock limit\n", what, n / 1e6);
      return;
   }
   if (mlock(p, n)) {
      printf("mlock: %s (%.1f MB) left swappable: %s\n", what, n / 1e6, strerror(errno));
      return;
   }
   *left -= span;
   mlock_mb += span / 1e6;
}

static void
lock_serve_memory(const struct slot *slots, int nslots, size_t kbytes_per_pos, size_t vbytes_per_pos, size_t ring_bytes,
      int V, int D, const void *kk, const void *vv, size_t kkbytes)
{
   const char *e = getenv("JB_MLOCK");
   if (e && atoi(e) == 0)
      return;
   struct rlimit rl;
   size_t left = 0;
   if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0)
      left = rl.rlim_cur == RLIM_INFINITY ? SIZE_MAX : (size_t)rl.rlim_cur;
   double t0 = now_ms(), lim = left == SIZE_MAX ? -1 : left / 1e6;
   char w[48];
   lock_hot("int8 head", head_e8, head_e8 ? (size_t)V * D : 0, &left);
   lock_hot("int8 head scales", head_sv, head_e8 ? (size_t)V * sizeof(float) : 0, &left);
   for (int i = 0; i < nslots; i++) {
      snprintf(w, sizeof(w), "slot %d keys", i);
      lock_hot(w, slots[i].kc, kbytes_per_pos * slots[i].cap, &left);
      snprintf(w, sizeof(w), "slot %d values", i);
      lock_hot(w, slots[i].vc, vbytes_per_pos * slots[i].cap, &left);
      snprintf(w, sizeof(w), "slot %d window", i);       /* k6v4 (ring_bytes 0: none) */
      lock_hot(w, slots[i].rk, ring_bytes, &left);
      lock_hot(w, slots[i].rv, ring_bytes, &left);
   }
   lock_hot("offset keys", kk, kkbytes, &left);
   lock_hot("offset values", vv, kkbytes, &left);
   printf("mlock: %.1f MB of the engine's own memory locked (limit %.0f MB) in %.0f ms\n", mlock_mb, lim,
          now_ms() - t0);
}

/* --kv-dir DIR (2026-11-29): SAVE / LOAD a slot's cached prefix as a file, so a fixed prompt (the planner's tool list,
 * a topic pack for cache-augmented answers) is computed once and swapped back in later instead of recomputed. Exact:
 * the same rows the slot held. Names are bare file names inside DIR (letters, digits, . _ -; no leading dot), nothing
 * else is ever opened. File: header, the n token ids, then keys and values per layer and head (rows 0..n-1, the
 * slot's own fp16 / float format), independent of the slot's size. */
static char kv_dir[512];
static uint64_t kv_fp;                              /* the model's identity: FNV-1a of the packs path + shape */

struct kvhdr {
   char magic[8];
   int32_t L, KV, hd, esz, n, D, V, zero;
   uint64_t fp;
};

static int
kv_file(const char *name, char *path, size_t len)
{
   if (!kv_dir[0] || !name[0] || name[0] == '.' || strlen(name) > 128)
      return -1;
   for (const char *s = name; *s; s++)
      if (!isalnum((unsigned char)*s) && *s != '-' && *s != '_' && *s != '.')
         return -1;
   snprintf(path, len, "%s/%s", kv_dir, name);
   return 0;
}

/* the header's esz for a cache format (float 4, half 2, k6v4 KVQ_ESZ) and its two row sizes */
static int
kv_fmt_esz(int fmt)
{
   return fmt == KVF_Q ? KVQ_ESZ : fmt ? 2 : 4;
}

static const char *
kv_save(const struct slot *sl, int n, const struct model *m, int fmt, const char *name, size_t *bytes)
{
   char path[700], tmp[760];
   if (kv_file(name, path, sizeof(path)))
      return "bad name or no --kv-dir";
   if (n < 1 || n > sl->ncached)
      return "the slot does not hold that many positions";
   snprintf(tmp, sizeof(tmp), "%s.tmp%d", path, (int)getpid());
   int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);   /* the user's own prompts: private */
   FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
   if (!f) {
      if (fd >= 0)
         close(fd);
      return strerror(errno);
   }
   struct kvhdr h = {"JBKV0001", m->L, m->KV, m->hd, kv_fmt_esz(fmt), n, m->D, m->V, fmt == KVF_Q ? KVQ_VERSION : 0,
                     slot_fp(sl, kv_fp)};
   int ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(sl->cid, sizeof(int32_t), n, f) == (size_t)n;
   for (int w = 0; w < 2 && ok; w++) {
      const char *base = w ? sl->vc : sl->kc;
      const size_t row = kv_rowb(fmt, w, m->hd);
      for (int lh = 0; lh < m->L * m->KV && ok; lh++)
         ok = fwrite(base + (size_t)lh * sl->cap * row, row, n, f) == (size_t)n;
   }
   if (fclose(f) || !ok) {
      unlink(tmp);
      return "write failed";
   }
   if (rename(tmp, path)) {
      unlink(tmp);
      return strerror(errno);
   }
   *bytes = sizeof(h) + (size_t)n * 4 + (size_t)m->L * m->KV * n * (kv_rowb(fmt, 0, m->hd) + kv_rowb(fmt, 1, m->hd));
   return NULL;
}

static const char *
kv_load_file(struct slot *sl, const struct model *m, int fmt, int W, const char *name, int *nout)
{
   char path[700];
   if (kv_file(name, path, sizeof(path)))
      return "bad name or no --kv-dir";
   FILE *f = fopen(path, "rb");
   if (!f)
      return strerror(errno);
   struct kvhdr h;
   struct stat st;
   const size_t rowk = kv_rowb(fmt, 0, m->hd), rowv = kv_rowb(fmt, 1, m->hd);
   int ok = fread(&h, sizeof(h), 1, f) == 1 && !memcmp(h.magic, "JBKV0001", 8) && h.L == m->L && h.KV == m->KV &&
            h.hd == m->hd && h.esz == kv_fmt_esz(fmt) && h.zero == (fmt == KVF_Q ? KVQ_VERSION : 0) &&
            h.D == m->D && h.V == m->V && h.fp == slot_fp(sl, kv_fp);
   if (!ok) {
      fclose(f);
      return "not a cache of this model / format";
   }
   if (h.n < 1 || h.n >= sl->cap || fstat(fileno(f), &st) ||
       (size_t)st.st_size != sizeof(h) + (size_t)h.n * 4 + (size_t)m->L * m->KV * h.n * (rowk + rowv)) {
      fclose(f);
      return "wrong size for this slot or truncated";
   }
   sl->ncached = 0;                                /* on any failure below the slot holds nothing */
   if (sl->rpos)                                   /* k6v4: the window's halves are not in the file */
      for (int i = 0; i < m->L * W; i++)
         sl->rpos[i] = -1;
   ok = fread(sl->cid, sizeof(int32_t), h.n, f) == (size_t)h.n;
   for (int i = 0; ok && i < h.n; i++)
      ok = sl->cid[i] >= 0 && sl->cid[i] < m->V;
   for (int w = 0; w < 2 && ok; w++) {
      char *base = w ? sl->vc : sl->kc;
      const size_t row = w ? rowv : rowk;
      for (int lh = 0; lh < m->L * m->KV && ok; lh++)
         ok = fread(base + (size_t)lh * sl->cap * row, row, h.n, f) == (size_t)h.n;
   }
   fclose(f);
   if (!ok)
      return "read failed";
   sl->ncached = h.n;
   *nout = h.n;
   return NULL;
}

/* --probe: answer "SCORE tag a b [a b ..]" (slot sl) once every span ends at or before `upto`; final: now, "nan" for
 * spans past it. Returns 1 = not yet (the caller keeps the line and asks again after the next decoded token). */
static int
probe_reply(struct conn *k, const char *ln, const struct slot *sl, int D, const float *Q, int upto, int final)
{
   char tag[32], out[1000];
   int o = 0, ab[2 * PROBE_SPANS], n = 0;
   if (!probe) {
      conn_send(k, "ERR no --probe\n");
      return 0;
   }
   if (sscanf(ln + 6, "%31s %n", tag, &o) < 1) {
      conn_send(k, "ERR SCORE tag a b [a b ..]\n");
      return 0;
   }
   for (const char *p = ln + 6 + o;;) {
      char *e;
      long v = strtol(p, &e, 10);
      if (e == p)
         break;
      if (n == 2 * PROBE_SPANS) {
         n = -1;
         break;
      }
      ab[n++] = (int)v;
      p = e;
   }
   if (n <= 0 || n % 2) {
      conn_send(k, "ERR SCORE tag a b [a b ..] (1..%d spans)\n", PROBE_SPANS);
      return 0;
   }
   for (int i = 0; i < n; i += 2)
      if (ab[i] < 0 || ab[i] >= ab[i + 1] || ab[i + 1] > sl->cap) {
         conn_send(k, "ERR SCORE %s: bad span %d %d\n", tag, ab[i], ab[i + 1]);
         return 0;
      }
   if (!final)
      for (int i = 0; i < n; i += 2)
         if (ab[i + 1] > upto)
            return 1;
   int w = snprintf(out, sizeof(out), "SCORES %s", tag);
   float *lv = probe_log_fd >= 0 ? malloc((size_t)D * sizeof(float)) : NULL;   /* --probe-log: each span's v */
   for (int i = 0; i < n; i += 2) {
      float sc[PROBE_HEADS];
      int bad = ab[i + 1] > upto || probe_score(probe, D, Q, sl->prec, sl->pval, ab[i], ab[i + 1], sc, lv);
      for (int h = 0; h < PROBE_HEADS; h++)
         w += bad ? snprintf(out + w, sizeof(out) - w, " nan") : snprintf(out + w, sizeof(out) - w, " %.4f", sc[h]);
      if (!bad && lv) {
         int nd = 0;                              /* the span's positions computed by CPU decode steps */
         for (int t = ab[i]; t < ab[i + 1]; t++)
            nd += sl->pval[t] == 2;
         probe_log_write(tag, i / 2, ab[i], ab[i + 1], nd, sc, lv, D);
      }
   }
   free(lv);
   conn_send(k, "%s\n", out);
   return 0;
}

static int
chat_serve(const char *sock, double max_s, struct ctx *c, const struct model *m, struct bufs *b, const char *backend,
      const char *pd, struct slot *slots, int nslots)
{
   const int T = m->T, V = m->V;
   kv_fp = 1469598103934665603ULL;
   for (const char *s = pd; s && *s; s++)
      kv_fp = (kv_fp ^ (unsigned char)*s) * 1099511628211ULL;
   kv_fp ^= ((uint64_t)m->L << 40) ^ ((uint64_t)m->D << 20) ^ (uint64_t)V;
   struct dbufs d = dbufs_new(m);
   float *lg = malloc((size_t)V * sizeof(float));
   int maxcap = 0;
   for (int i = 0; i < nslots; i++)
      maxcap = slots[i].cap > maxcap ? slots[i].cap : maxcap;
   int32_t *req = malloc((size_t)maxcap * sizeof(int32_t));
   int32_t *ids = malloc((size_t)(T + 1) * sizeof(int32_t));
   int32_t *ids2 = malloc((size_t)(T + 1) * sizeof(int32_t));   /* --pair: the second chunk's */
   double chunk_est = 0, dec_est = 0;               /* running estimates (ms): one chunk, one decode step */
   long npairs = 0;
   double t_start = now_ms();
   /* --ref never chunks (the CPU reference emulates the NPU's 8-bit arithmetic: slower and less exact than decode),
    * unless JB_SERVE_REF_CHUNK=1 (tests the serving loop's chunk path without the NPU) */
   int ref_chunk = getenv("JB_SERVE_REF_CHUNK") ? atoi(getenv("JB_SERVE_REF_CHUNK")) : 0;   /* 2: always chunk */

   if (strlen(sock) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
      fprintf(stderr, "serve: socket path too long (%zu bytes): %s\n", strlen(sock), sock);
      status_write("error socket path too long");
      return 2;
   }
   unlink(sock);
   int ls = socket(AF_UNIX, SOCK_STREAM, 0);
   struct sockaddr_un sa = {.sun_family = AF_UNIX};
   snprintf(sa.sun_path, sizeof(sa.sun_path), "%s", sock);
   if (ls < 0 || bind(ls, (struct sockaddr *)&sa, sizeof(sa)) || listen(ls, 1)) {
      perror("serve: socket");
      return 2;
   }
   char sl_list[256] = "", lo_list[400] = "", info[1160], pr_info[120] = "", kq_info[48] = "";
   for (int i = 0, o = 0; i < nslots && o < (int)sizeof(sl_list) - 16; i++)
      o += snprintf(sl_list + o, sizeof(sl_list) - o, "%s%d", i ? ", " : "", slots[i].cap);
   if (probe)                                     /* only with --probe: the READY line is unchanged without it */
      snprintf(pr_info, sizeof(pr_info), ", \"probe\": {\"name\": \"%.60s\", \"layer\": %d%s}", probe->name,
               probe->layer, probe_log_fd >= 0 ? ", \"log\": 1" : "");
   if (b->kv16 == KVF_Q)                          /* only with JB_KVQ=1: the READY line is unchanged without it */
      snprintf(kq_info, sizeof(kq_info), ", \"kvq\": {\"window\": %d}", b->W);
   for (int i = 0, o = 0; i < nslots && o < (int)sizeof(lo_list) - 80; i++)   /* "lora": {"slot": "name", ..} */
      if (slots[i].lora)
         o += snprintf(lo_list + o, sizeof(lo_list) - o, "%s\"%d\": \"%s\"", o ? ", " : "", i, slots[i].lora->name);
   snprintf(info, sizeof(info), "{\"backend\": \"%s\", \"packs\": \"%s\", \"layers\": %d, \"dim\": %d, \"vocab\": %d, "
            "\"chunk\": %d, \"ctx\": %d, \"slots\": [%s], \"offset_chunks\": 1, \"kv16\": %d, \"head8\": %d, "
            "\"max_s\": %.0f, \"mlock_mb\": %.0f, \"kv_files\": %d, \"pair\": %d, \"lora\": {%s}%s%s}", backend, pd,
            m->L, m->D, V, T, slots[0].cap, sl_list, b->kv16 == 1, head_e8 != NULL, max_s, mlock_mb, kv_dir[0] != 0,
            serve_pairing != NULL, lo_list, pr_info, kq_info);
   status_write("ready %s", info);
   printf("serve: listening on %s %s\n", sock, info);
   fflush(stdout);
   int quit = 0;
   while (!quit) {
      struct pollfd pf = {ls, POLLIN, 0};
      if (max_s > 0 && now_ms() - t_start > max_s * 1e3) {
         printf("serve: session time limit (%.0f s) reached\n", max_s);
         break;
      }
      if (poll(&pf, 1, 1000) <= 0)
         continue;
      struct conn *k = calloc(1, sizeof(*k));
      k->fd = accept(ls, NULL, NULL);
      if (k->fd < 0) {
         free(k);
         continue;
      }
      printf("serve: client connected\n");
      fflush(stdout);
      if (conn_send(k, "READY %s\n", info))
         goto drop;
      int cur = 0;                                 /* this connection's slot (SLOT k) */
      for (;;) {
         char *ln;
         int r = conn_line(k, &ln, 1000);
         if (r < 0)
            break;
         if (r == 0) {
            if (max_s > 0 && now_ms() - t_start > max_s * 1e3) {
               conn_send(k, "ERR session time limit reached: the engine stops\n");
               quit = 1;
               break;
            }
            continue;
         }
         struct slot *sl = &slots[cur];
         if (!strcmp(ln, "QUIT")) {
            quit = 1;
            break;
         }
         if (!strcmp(ln, "INFO")) {
            conn_send(k, "INFO {\"slot\": %d, \"cached\": %d, \"cap\": %d, \"chunk_ms\": %.1f, \"decode_ms\": %.1f, "
                      "\"uptime_s\": %.0f}\n", cur, sl->ncached, sl->cap, chunk_est, dec_est,
                      (now_ms() - t_start) / 1e3);
            continue;
         }
         if (!strcmp(ln, "STOP"))
            continue;                              /* nothing running */
         if (!strcmp(ln, "RESET")) {
            sl->ncached = 0;
            conn_send(k, "OK\n");
            continue;
         }
         if (!strncmp(ln, "SAVE ", 5) || !strncmp(ln, "LOAD ", 5)) {   /* SAVE n name / LOAD name (--kv-dir) */
            const int fmt = b->kv16;
            double t0 = now_ms();
            const char *err;
            if (ln[0] == 'S') {
               int cnt = 0, o = 0;
               size_t bytes = 0;
               err = sscanf(ln + 5, "%d %n", &cnt, &o) == 1 ? kv_save(sl, cnt, m, fmt, ln + 5 + o, &bytes) : "usage";
               if (!err)
                  conn_send(k, "OK %d %zu %.1f\n", cnt, bytes, now_ms() - t0);
            } else {
               int cnt = 0;
               err = kv_load_file(sl, m, fmt, b->W, ln + 5, &cnt);
               if (sl->pval)                       /* --probe: a loaded prefix comes without states */
                  memset(sl->pval, 0, sl->cap);
               if (!err)
                  conn_send(k, "OK %d %.1f\n", cnt, now_ms() - t0);
            }
            if (err)
               conn_send(k, "ERR %s\n", err);
            else {
               printf("serve: slot %d %s %.0f ms\n", cur, ln, now_ms() - t0);
               fflush(stdout);
            }
            continue;
         }
         if (!strncmp(ln, "SLOT ", 5)) {
            int want = atoi(ln + 5);
            if (want < 0 || want >= nslots) {
               conn_send(k, "ERR no slot %d (the engine has %d)\n", want, nslots);
               continue;
            }
            cur = want;
            conn_send(k, "OK %d %d %d\n", cur, slots[cur].cap, slots[cur].ncached);
            continue;
         }
         if (!strncmp(ln, "SCORE ", 6)) {          /* --probe */
            probe_reply(k, ln, sl, m->D, m->Q, sl->ncached, 1);
            continue;
         }
         int max_new, top_k, n;
         float temp, top_p, rep_pen;
         unsigned long long seed;
         int off;
         if (strncmp(ln, "GEN ", 4) ||
             sscanf(ln + 4, "%d %f %d %f %f %llu %d%n", &max_new, &temp, &top_k, &top_p, &rep_pen, &seed, &n, &off) != 7) {
            conn_send(k, "ERR bad request\n");
            continue;
         }
         const int cap = sl->cap;
         int32_t *cid = sl->cid;
         if (n < 1 || n >= cap) {
            conn_send(k, "ERR context full: %d tokens, the cache holds %d\n", n, cap);
            continue;
         }
         char *p = ln + 4 + off;
         int bad = 0;
         for (int i = 0; i < n; i++) {
            char *e;
            long v = strtol(p, &e, 10);
            if (e == p || v < 0 || v >= V) {
               bad = 1;
               break;
            }
            req[i] = (int32_t)v;
            p = e;
         }
         if (bad) {
            conn_send(k, "ERR bad token ids\n");
            continue;
         }
         rng_s = seed ? seed : 0x9E3779B97F4A7C15ULL;
         serve_gens++;                             /* --probe-log: the records' GEN count */
         b->kc = sl->kc;                           /* this slot's cache */
         b->vc = sl->vc;
         b->rk = sl->rk;                           /* k6v4: and its window */
         b->rv = sl->rv;
         b->rpos = sl->rpos;
         b->cap = cap;
         b->lora = sl->lora;                       /* and its adapter */
         b->prec = sl->prec;                       /* and its probe states (NULL: no --probe) */
         b->pval = sl->pval;

         /* prompt: reuse the cached prefix; then, segment by segment, the cheaper of an NPU chunk (T positions
          * wherever they fall: offset chunks) and CPU decode steps */
         int pfx = 0;
         while (pfx < sl->ncached && pfx < n && cid[pfx] == req[pfx])
            pfx++;
         if (pfx >= n)
            pfx = n - 1;                           /* the last token again: its logits */
         sl->ncached = pfx;                        /* from here on the cache past pfx is being rewritten */
         double tq = now_ms(), tp[4] = {0}, tc[8] = {0};
         int newt = n - pfx, pos = pfx, nchunk = 0, ndec = 0, failed = 0;
         int can_chunk = (!c->ref || ref_chunk > 0) && cap >= T + 1;
         if (pos == 0) {                           /* position 0 (the template token) always on the CPU */
            double t0 = now_ms();
            decode_step(m, b, &d, 0, req[0], n == 1 ? lg : NULL, tp);
            double dm = now_ms() - t0;
            dec_est = dec_est > 0 ? 0.8 * dec_est + 0.2 * dm : dm;
            pos = 1;
            ndec++;
         }
         while (pos < n) {
            int seg = n - pos < T ? n - pos : T;
            int use = can_chunk && seg > 1 && (ref_chunk >= 2 ||
                                               (chunk_est > 0 && dec_est > 0 ? chunk_est < seg * dec_est : seg >= 16));
            if (!use) {
               for (; pos < n; pos++) {
                  double t0 = now_ms();
                  decode_step(m, b, &d, pos, req[pos], pos == n - 1 ? lg : NULL, tp);
                  double dm = now_ms() - t0;
                  dec_est = dec_est > 0 ? 0.8 * dec_est + 0.2 * dm : dm;
                  ndec++;
               }
               break;
            }
            int p0 = pos - 1;
            if (p0 + T + 1 > cap)                  /* near the slot's end: start earlier, recompute a few rows */
               p0 = cap - T - 1;
            int end = p0 + T + 1 < n ? p0 + T + 1 : n;   /* this chunk completes positions pos .. end-1 */
            /* --pair (2026-12-01): this chunk and the next together (chunk_pair: one's glue while the NPU runs the
             * other's step) when this one is full, the next is worth a chunk by the same rule, and both fit the slot
             * without the near-end shift. Same logits and cache rows as the two chunks one after the other. */
            if (serve_pairing && end < n && p0 + 2 * T + 1 <= cap) {
               int segB = n - end < T ? n - end : T;
               int useB = segB > 1 && (chunk_est > 0 && dec_est > 0 ? chunk_est < segB * dec_est : segB >= 16);
               if (useB) {
                  int p0B = end - 1, endB = p0B + T + 1 < n ? p0B + T + 1 : n;
                  for (int i = 0; i <= T; i++) {
                     ids[i] = req[p0 + i];               /* A is full: p0 + T < n */
                     ids2[i] = p0B + i < n ? req[p0B + i] : 2;
                  }
                  pairing_share(serve_pairing, b);
                  struct strm A = {.b = b, .ids = ids, .nl = 1, .r0 = T, .p0 = p0, .tp = tc, .ob = serve_pairing->oa};
                  struct strm B = {.b = &serve_pairing->b, .ids = ids2, .nl = 1, .r0 = endB - 1 - p0B, .p0 = p0B,
                                   .tp = tc, .ob = serve_pairing->ob};
                  double t0 = now_ms();
                  int rc = chunk_pair(c, m, &A, &B);
                  if (rc) {
                     conn_send(k, "ERR chunk failed (%d)\n", rc);
                     failed = 1;
                     break;
                  }
                  printf("serve: chunk pair at p0 = %d and %d in %.0f ms (chunk estimate %.0f ms; NPU wait %.0f, "
                         "read-out %.0f ms)\n", p0, p0B, now_ms() - t0, chunk_est, A.t_wait + B.t_wait,
                         A.t_ro + B.t_ro);
                  if (endB == n)
                     memcpy(lg, serve_pairing->b.lg, (size_t)V * sizeof(float));
                  pos = endB;
                  nchunk += 2;
                  npairs++;
                  continue;
               }
            }
            for (int i = 0; i <= T; i++)
               ids[i] = p0 + i < n ? req[p0 + i] : 2;     /* padding after the prompt (causal: never seen by it) */
            double t0 = now_ms();
            int rc = chunk(c, m, b, NULL, ids, 1, end - 1 - p0, p0, NULL, tc);
            if (rc) {
               conn_send(k, "ERR chunk failed (%d)\n", rc);
               failed = 1;
               break;
            }
            double cm = now_ms() - t0;
            chunk_est = chunk_est > 0 ? 0.5 * chunk_est + 0.5 * cm : cm;
            if (end == n)
               memcpy(lg, b->lg, (size_t)V * sizeof(float));
            pos = end;
            nchunk++;
         }
         if (failed) {
            quit = 1;
            break;
         }
         memcpy(cid + pfx, req + pfx, (size_t)(n - pfx) * sizeof(int32_t));
         sl->ncached = n;
         double pms = now_ms() - tq;
         char path[48];
         if (nchunk)
            snprintf(path, sizeof(path), "%s%s", c->ref ? "cpu-chunk" : "npu-chunk", ndec ? "+decode" : "");
         else
            snprintf(path, sizeof(path), "decode");
         if (conn_send(k, "PREFILL %.1f %s %d %d %d\n", pms, path, newt, nchunk, ndec))
            break;

         /* generate */
         int gpos = n, gen = 0;
         const char *why = "length";
         double tg = now_ms();
         int dropped = 0;
         char *pend[8];                            /* --probe: SCOREs waiting for their positions */
         int npend = 0;
         while (gen < max_new) {
            int tok = sample(lg, V, cid, gpos, temp, top_k, top_p, rep_pen);
            gen++;
            if (conn_send(k, "TOK %d\n", tok)) {
               dropped = 1;
               break;
            }
            if (tok == 2 || tok == 0) {            /* <|im_end|>, <|endoftext|> */
               why = "stop";
               break;
            }
            if (gpos >= cap) {
               why = "context";
               break;
            }
            char *stl;
            int r2 = conn_line(k, &stl, 0);
            if (r2 < 0) {
               dropped = 1;
               break;
            }
            if (r2 == 1 && !strcmp(stl, "STOP")) {
               why = "user";
               break;
            }
            if (r2 == 1 && !strncmp(stl, "SCORE ", 6) && probe_reply(k, stl, sl, m->D, m->Q, gpos, 0)) {
               if (npend < 8)
                  pend[npend++] = strdup(stl);
               else
                  probe_reply(k, stl, sl, m->D, m->Q, gpos, 1);
            }
            double t0 = now_ms();
            decode_step(m, b, &d, gpos, tok, lg, tp);
            double dm = now_ms() - t0;
            dec_est = 0.8 * dec_est + 0.2 * dm;
            cid[gpos++] = tok;
            sl->ncached = gpos;
            for (int q = 0; q < npend;)            /* --probe: queued SCOREs whose positions now exist, in order */
               if (!probe_reply(k, pend[q], sl, m->D, m->Q, gpos, 0)) {
                  free(pend[q]);
                  memmove(pend + q, pend + q + 1, (size_t)(--npend - q) * sizeof(*pend));
               } else
                  q++;
         }
         for (int q = 0; q < npend; q++) {         /* the rest now ("nan" past the last decoded position) */
            if (!dropped)
               probe_reply(k, pend[q], sl, m->D, m->Q, gpos, 1);
            free(pend[q]);
         }
         if (dropped)
            break;
         double gms = now_ms() - tg;
         conn_send(k, "END %s %d %.1f %.1f\n", why, gen, gen ? gms / gen : 0.0, pms);
         printf("serve: slot %d prompt %d tokens (%d new: %d chunks, %d decode steps, %s) %.0f ms; %d generated, %.1f "
                "ms per token (%s)\n", cur, n, newt, nchunk, ndec, path, pms, gen, gen ? gms / gen : 0.0, why);
         fflush(stdout);
      }
   drop:
      close(k->fd);
      free(k);
      printf("serve: client gone\n");
      fflush(stdout);
   }
   close(ls);
   unlink(sock);
   status_write("stopped");
   return 0;
}

/* --offset-test: n positions' logits a vs the decode path's ref [n, V] */
static void
cmp_logits(const char *what, const float *a, const float *ref, int n, int V)
{
   double kl_sum = 0, kl_max = 0, dmax = 0;
   int top = 0;
   for (int i = 0; i < n; i++) {
      const float *x = a + (size_t)i * V, *r = ref + (size_t)i * V;
      double mx = -1e30, mr = -1e30, zx = 0, zr = 0, kl = 0;
      int ax = 0, ar = 0;
      for (int v = 0; v < V; v++) {
         if (x[v] > mx) {
            mx = x[v];
            ax = v;
         }
         if (r[v] > mr) {
            mr = r[v];
            ar = v;
         }
         dmax = fmax(dmax, fabs((double)x[v] - r[v]));
      }
      for (int v = 0; v < V; v++) {
         zx += exp(x[v] - mx);
         zr += exp(r[v] - mr);
      }
      double lzx = log(zx) + mx, lzr = log(zr) + mr;
      for (int v = 0; v < V; v++)
         kl += exp(r[v] - lzr) * ((r[v] - lzr) - (x[v] - lzx));
      kl_sum += kl;
      kl_max = fmax(kl_max, kl);
      top += ax == ar;
   }
   printf("%s: %d positions, KL(decode || chunk) mean %.3g max %.3g, top-1 agree %.1f%%, max |logit diff| %.3g\n",
          what, n, kl_sum / n, kl_max, 100.0 * top / n, dmax);
   printf("{\"test\": \"%s\", \"kl_mean\": %.4g, \"kl_max\": %.4g, \"top1\": %.4f, \"max_diff\": %.4g}\n", what,
          kl_sum / n, kl_max, (double)top / n, dmax);
   fflush(stdout);
}

int
main(int argc, char **argv)
{
   bool ref = true, offline = false, all = false, zero = false;
   int repeat = 1, generate = 0, coef_check = 0, ctxn = 1024, offset_test = -1, pair_test = -1, pair_serve = 0;
   double glue_bench = -1;
   int bench_p0 = 0;                              /* --glue-bench --bench-p0 P: a chunk at p0 = P */
   double max_s = 0;
   const char *teacher = NULL, *serve_sock = NULL, *slots_arg = NULL, *tokp = NULL;
   const char *pd = NULL, *auxp = NULL, *promptp = NULL, *outp = NULL, *dump = NULL;
   const char *lora_arg[8];                       /* --lora FILE[@SLOT] */
   int nlora = 0, lora_chk = 0, probe_chk = 0;
   const char *probe_arg = NULL;                  /* --probe FILE */
   const char *probe_log_arg = NULL;              /* --probe-log FILE */
   double probe_log_gb = 16;                      /* --probe-log-max-gb N */
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--npu"))
         ref = false;
      else if (!strcmp(argv[i], "--ref"))
         ref = true;
      else if (!strcmp(argv[i], "--offline"))
         offline = true;
      else if (!strcmp(argv[i], "--readout") && i + 1 < argc && (!strcmp(argv[i + 1], "zero") ||
                                                                  !strcmp(argv[i + 1], "copy")))
         zero = !strcmp(argv[++i], "zero");
      else if (!strcmp(argv[i], "--all"))
         all = true;
      else if (!strcmp(argv[i], "--generate") && i + 1 < argc)
         generate = atoi(argv[++i]) > 0 ? atoi(argv[i]) : 0;
      else if (!strcmp(argv[i], "--coef-check"))
         coef_check = 1;
      else if (!strcmp(argv[i], "--serve") && i + 1 < argc)
         serve_sock = argv[++i];
      else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
         ctxn = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--slots") && i + 1 < argc)
         slots_arg = argv[++i];
      else if (!strcmp(argv[i], "--kv-dir") && i + 1 < argc)
         snprintf(kv_dir, sizeof(kv_dir), "%s", argv[++i]);
      else if (!strcmp(argv[i], "--offset-test") && i + 1 < argc)
         offset_test = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--pair-test") && i + 1 < argc)
         pair_test = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--pair"))
         pair_serve = 1;
      else if (!strcmp(argv[i], "--lora") && i + 1 < argc) {
         if (nlora == 8) {
            fprintf(stderr, "--lora: at most 8\n");
            return 2;
         }
         lora_arg[nlora++] = argv[++i];
      }
      else if (!strcmp(argv[i], "--lora-check"))
         lora_chk = 1;
      else if (!strcmp(argv[i], "--probe") && i + 1 < argc)
         probe_arg = argv[++i];
      else if (!strcmp(argv[i], "--probe-check"))
         probe_chk = 1;
      else if (!strcmp(argv[i], "--probe-log") && i + 1 < argc)
         probe_log_arg = argv[++i];
      else if (!strcmp(argv[i], "--probe-log-max-gb") && i + 1 < argc)
         probe_log_gb = atof(argv[++i]);
      else if (!strcmp(argv[i], "--bench-p0") && i + 1 < argc)
         bench_p0 = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--glue-bench") && i + 1 < argc) {
         glue_bench = atof(argv[++i]);
         ref = 1;
      }
      else if (!strcmp(argv[i], "--tokens") && i + 1 < argc)
         tokp = argv[++i];
      else if (!strcmp(argv[i], "--max-s") && i + 1 < argc)
         max_s = atof(argv[++i]);
      else if (!strcmp(argv[i], "--teacher") && i + 1 < argc)
         teacher = argv[++i];
      else if (!strcmp(argv[i], "--repeat") && i + 1 < argc)
         repeat = atoi(argv[++i]) > 0 ? atoi(argv[i]) : 1;
      else if (!strcmp(argv[i], "--out") && i + 1 < argc)
         outp = argv[++i];
      else if (!strcmp(argv[i], "--dump") && i + 1 < argc)
         dump = argv[++i];
      else if (!pd)
         pd = argv[i];
      else if (!auxp)
         auxp = argv[i];
      else
         promptp = argv[i];
   }
   if (!pd || !auxp || (!promptp && !serve_sock && offset_test < 0 && pair_test < 0 && !lora_chk && !probe_chk) ||
       ((offset_test >= 0 || pair_test >= 0) && !tokp) || (lora_chk && !nlora) || (probe_chk && !probe_arg)) {
      fprintf(stderr, "usage: jb_prefill [--npu|--ref] [--readout copy|zero] [--offline] [--all] [--repeat N] [--generate N] [--teacher LOGITS] "
                      "[--dump DIR] [--out LOGITS] PACK_DIR AUX PROMPT\n"
                      "       jb_prefill [--npu|--ref] --serve SOCKET [--ctx N | --slots N0,N1,..] [--max-s S] [--pair] PACK_DIR AUX"
                      "  (chat engine)\n"
                      "       jb_prefill [--npu|--ref] --offset-test P --tokens IDS.i32 PACK_DIR AUX  (offset chunk check)\n"
                      "       jb_prefill [--npu|--ref] [--all] [--repeat N] --pair-test P --tokens IDS.i32 PACK_DIR AUX"
                      "  (two chunks interleaved)\n"
                      "       --lora FILE[@SLOT] (LoRA side path; --serve: that slot's), --lora-check (its math, then exit)\n"
                      "       --probe FILE (--serve: topic probe, SCORE requests), --probe-check (its math, then exit)\n"
                      "       --probe-log FILE [--probe-log-max-gb N] (with --probe: each scored span's state appended "
                      "to FILE, default limit 16 GB)\n");
      return 2;
   }
   if (probe_arg && !serve_sock && !probe_chk) {
      fprintf(stderr, "--probe: with --serve (its SCORE requests) or --probe-check\n");
      return 2;
   }
   if (probe_log_arg && (!probe_arg || !(probe_log_gb > 0))) {
      fprintf(stderr, "--probe-log: needs --probe, and --probe-log-max-gb above 0\n");
      return 2;
   }
   if (nlora && promptp) {
      fprintf(stderr, "--lora: not with a PROMPT file (its position-0 K / V have no adapter); use --serve, "
                      "--offset-test or --pair-test\n");
      return 2;
   }
   static char stp[600];
   if (serve_sock) {
      snprintf(stp, sizeof(stp), "%s.status", serve_sock);
      status_path = stp;
      status_write("starting");
   }
   double t_start = now_ms();
   struct jba aux, pr = {0};
   if (!read_jba(auxp, &aux) || (promptp && !read_jba(promptp, &pr)))
      return 2;
   const int32_t *cfg = need(&aux, "cfg", 2);
   int L = cfg[0], D = cfg[1], H = cfg[2], KV = cfg[3], hd = cfg[4], I = cfg[5], V = cfg[6], qpow2 = cfg[7];
   int bdown = cfg[8], T = cfg[9];
   float eps = *(float *)need(&aux, "eps", 0);
   const uint16_t *embed = need(&aux, "embed", 3);
   const float *Q = need(&aux, "Q", 0), *Hs = need(&aux, "Hs", 0), *normw = need(&aux, "norm", 0);
   const double *inv_freq = need(&aux, "inv_freq", 1);
   const int32_t *rope = need(&aux, "rope", 2);
   /* --lora: the adapters (and --lora-check) before the packs load */
   struct lora *loras[8];
   int lora_slot[8];
   for (int i = 0; i < nlora; i++) {
      char path[512];
      snprintf(path, sizeof(path), "%s", lora_arg[i]);
      char *at = strrchr(path, '@');
      lora_slot[i] = 0;
      if (at) {
         lora_slot[i] = atoi(at + 1);
         *at = 0;
      }
      if (!(loras[i] = lora_load(path, L, D, H, KV, hd, qpow2, Q)))
         return 2;
      printf("lora: %s, ranks q %d k %d v %d%s", loras[i]->name, loras[i]->r[0], loras[i]->r[1], loras[i]->r[2],
             serve_sock ? "" : "\n");
      if (serve_sock)
         printf(" -> slot %d\n", lora_slot[i]);
      if (lora_chk && lora_check(loras[i], L, D, (H + 2 * KV) * hd))
         return 1;
   }
   if (probe_arg) {                               /* --probe: after the adapters, before the packs */
      if (!qpow2) {
         fprintf(stderr, "--probe: needs a power-of-two width (the FWHT rotation)\n");
         return 2;
      }
      if (!(probe = probe_load(probe_arg, L, D)))
         return 2;
      printf("probe: %s, layer %d, hidden %d, heads source subject support\n", probe->name, probe->layer, probe->hid);
      if (probe_log_arg && probe_log_open(probe_log_arg, probe_log_gb, D))
         return 2;
      if (probe_chk)
         return probe_check(probe, D, Q);
   }
   if (lora_chk)
      return 0;
   if (nlora > 1 && !serve_sock) {
      fprintf(stderr, "--lora: one adapter per run (several: --serve, one per slot)\n");
      return 2;
   }
   if (getenv("JB_HEAD8") && atoi(getenv("JB_HEAD8")) > 0 && D % 16 == 0) {
      double th = now_ms();
      head_e8 = malloc((size_t)V * D);
      head_sv = malloc((size_t)V * sizeof(float));
      head_xq = malloc((size_t)D * sizeof(int16_t));
      jbg_head_i8_build(embed, V, D, head_e8, head_sv);
      long pg = sysconf(_SC_PAGESIZE);              /* drop the bf16 table's pages; lookups fault single rows */
      uintptr_t a0 = ((uintptr_t)embed + pg - 1) & ~(uintptr_t)(pg - 1);
      uintptr_t a1 = ((uintptr_t)embed + (size_t)V * D * 2) & ~(uintptr_t)(pg - 1);
      if (a1 > a0) {
         madvise((void *)a0, a1 - a0, MADV_DONTNEED);
         madvise((void *)a0, a1 - a0, MADV_RANDOM);
      }
      printf("int8 head: %.1f MB built in %.0f ms (bf16 table pages dropped)\n", (double)V * D / 1e6, now_ms() - th);
   }
   struct rec *idsr = promptp ? find(&pr, "ids") : NULL;
   if (promptp && (!idsr || (int)idsr->dims[0] != T + 1)) {
      fprintf(stderr, "prompt: need %d token ids\n", T + 1);
      return 2;
   }
   const int32_t *ids = idsr ? idsr->data : NULL;
   int32_t *tok = NULL;
   int ntok = 0;
   int need_tok = offset_test >= 0 ? offset_test + T + 1 : pair_test >= 0 ? pair_test + 2 * T + 1 : 0;
   if (need_tok) {
      FILE *f = fopen(tokp, "rb");
      if (!f) {
         perror(tokp);
         return 2;
      }
      fseek(f, 0, SEEK_END);
      ntok = (int)(ftell(f) / 4);
      fseek(f, 0, SEEK_SET);
      tok = malloc((size_t)ntok * 4);
      if (fread(tok, 4, ntok, f) != (size_t)ntok) {
         fprintf(stderr, "%s: short read\n", tokp);
         return 2;
      }
      fclose(f);
      if (ntok < need_tok) {
         fprintf(stderr, "%s: needs %d token ids, %s has %d\n", offset_test >= 0 ? "--offset-test" : "--pair-test",
                 need_tok, tokp, ntok);
         return 2;
      }
   }
   printf("jb_prefill: %d layers, D %d, H %d / KV %d x %d, I %d, vocab %d, %d tokens after position 0, backend %s\n",
          L, D, H, KV, hd, I, V, T, ref ? "ref (CPU int8)" : offline ? "npu (fake)" : "npu");

   /* packs: load every step; NPU: compile and free the weights; ref: keep the weights */
   static struct pack packs[MAX_PACKS];
   static struct step steps[MAX_PACKS];
   bool offline_fill = !ref && offline && getenv("JB_OFFLINE_FILL") && atoi(getenv("JB_OFFLINE_FILL")) > 0;
   struct ctx c = {.ref = ref, .zero = zero && !ref, .fill = offline_fill, .T = T, .bench = glue_bench >= 0,
                   .bench_ms = glue_bench};
   struct pipe_ml_device *dev = NULL;
   if (!ref) {
      int fd = open_etnaviv(offline);
      c.ps = fd < 0 ? NULL : etna_drm_screen_create(fd);
      dev = c.ps && c.ps->get_ml_device ? c.ps->get_ml_device(c.ps) : NULL;
      if (!dev) {
         fprintf(stderr, "no NPU ML device\n");
         return 2;
      }
   }
   /* --serve on the NPU decodes from the NPU's buffers unless JB_DECODE_COEF=0 */
   int decode_coef = !ref && (getenv("JB_DECODE_COEF") ? atoi(getenv("JB_DECODE_COEF")) > 0 : serve_sock != NULL);
   long ck_jobs = 0, ck_bad = 0, ck_bytes = 0;     /* --coef-check, per pack right after its compile */
   double ck_ms = 0;
   double tc = now_ms();
   for (int l = 0; l < L; l++) {
      if (l % 2 == 0) {                          /* progress, flushed: a swap stall shows up as a stopped counter
                                                  * (incidents/2026-11-23-1537-LLMP2-prefill2-swap-stall) */
         long avail = -1;
         FILE *mf = fopen("/proc/meminfo", "r");
         char ln[128];
         while (mf && fgets(ln, sizeof(ln), mf))
            if (sscanf(ln, "MemAvailable: %ld", &avail) == 1)
               break;
         if (mf)
            fclose(mf);
         printf("loading layer %d / %d (%.0f ms, MemAvailable %ld MB)\n", l, L, now_ms() - tc, avail / 1024);
         status_write("loading %d %d %.0f %ld", l, L, now_ms() - tc, avail / 1024);
         fflush(stdout);
      }
      for (int s = 0; s < 4; s++) {
         struct pack *k = &packs[l * 4 + s];
         char path[512];
         snprintf(k->name, sizeof(k->name), "L%02d_%s_t%d", l, STEPS[s], T);
         snprintf(path, sizeof(path), "%.400s/%.60s.jbp", pd, k->name);
         k->step = s;
         if (!load_pack(k, path))
            return 2;
         if (l > 0) {                             /* one set of read-back buffers per step kind, not per layer: the
                                                   * steps run one after another and each output is consumed before
                                                   * the next layer's same step (1.7B: -184 MiB; incident
                                                   * 2026-11-23-1537-LLMP2-prefill2-swap-stall) */
            struct pack *k0 = &packs[s];
            bool same = k->n_out == k0->n_out;
            for (unsigned o = 0; same && o < k->n_out; o++)
               same = k->out_idx[o] == k0->out_idx[o] &&
                      k->expected_bytes[k->out_idx[o]] == k0->expected_bytes[k0->out_idx[o]];
            for (unsigned o = 0; same && o < k->n_out; o++) {
               free(k->outs[o]);
               k->outs[o] = k0->outs[o];
            }
         }
         if (!ref) {
            k->sg = dev->ml_subgraph_create(dev, k->OPS, k->n_ops);
            if (!k->sg) {
               fprintf(stderr, "%s: ml_subgraph_create failed\n", k->name);
               return 3;
            }
         }
         step_setup(&steps[l * 4 + s], k, &aux, l, T);
         if (!ref) {                              /* each job's coefficient buffer (job j = the j-th NN job) */
            struct step *S = &steps[l * 4 + s];
            for (int j = 0; j < S->nj; j++) {
               struct etna_ml_llm_coefs e;
               if (etna_ml_llm_coefs(k->sg, j, &e) || !e.pointwise || e.zrl_bits || (int)e.output_channels != S->n[j] ||
                   (int)e.input_channels != S->wic[j]) {
                  if (decode_coef || coef_check) {
                     fprintf(stderr, "%s job %d: no usable coefficient buffer\n", k->name, j);
                     return 3;
                  }
                  continue;
               }
               S->cf[j] = (struct jbg_coef){e.map, (int)e.cores, (int)e.header_size, (int)e.kernels_per_core,
                                            (int)e.superblocks, (int)e.input_channels, (int)e.output_channels,
                                            (int)e.stride, (int)e.weight_zero_point};
               int kis0 = ((int)e.kernels_per_core + (int)e.superblocks - 1) / (int)e.superblocks;
               if (kis0 > 64) {
                  fprintf(stderr, "%s job %d: %d kernels per superblock (> 64)\n", k->name, j, kis0);
                  return 3;
               }
               if (coef_check) {                  /* decoded buffer = the pack's weights (still here)? */
                  double tq = now_ms();
                  size_t nb = (size_t)S->n[j] * S->wic[j];
                  int8_t *w = malloc(nb);
                  jbg_coef_decode(&S->cf[j], w);
                  int diff = memcmp(w, S->w[j], nb) != 0;
                  if (diff && ck_bad < 5)
                     printf("coef-check: %s job %d DIFFERS (%d x %d, stride %d, superblocks %d, cores %d)\n", k->name,
                            j, S->n[j], S->wic[j], S->cf[j].stride, S->cf[j].superblocks, S->cf[j].cores);
                  ck_bad += diff;
                  ck_jobs++;
                  ck_bytes += nb;
                  free(w);
                  ck_ms += now_ms() - tq;
               }
            }
         }
         free(k->input);                          /* the pack's test input / expected outputs: not needed here */
         k->input = NULL;
         for (unsigned o = 0; o < k->n_out; o++) {
            free(k->expected[k->out_idx[o]]);
            k->expected[k->out_idx[o]] = NULL;
         }
         if (c.bench) {                            /* the step's size for the emulated NPU; outputs: fixed random
                                                   * levels (a tiny LCG, the same every run); no weights kept */
            struct step *S = &steps[l * 4 + s];
            for (int j = 0; j < S->nj; j++) {
               c.bench_macs += (double)S->n[j] * S->wic[j];
               S->w[j] = NULL;
            }
            uint32_t r = 12345u + s;              /* (layers may share one set of buffers: same bytes again) */
            for (unsigned o = 0; o < k->n_out; o++)
               for (size_t e = 0; e < k->expected_bytes[k->out_idx[o]]; e++) {
                  r = r * 1664525u + 1013904223u;
                  ((int8_t *)k->outs[o])[e] = (int8_t)((int)(r >> 26) - 32);   /* -32 .. 31 */
               }
            for (unsigned i = 0; i < k->n_t; i++)
               if (k->T[i].is_constant) {
                  free(k->T[i].data);
                  k->T[i].data = k->PT[i].data = NULL;
               }
         }
         if (!ref && !offline_fill && ((!generate && !teacher && !serve_sock && offset_test < 0 && pair_test < 0) || decode_coef))   /* decode from kept
                                                                                                  * weights: keep them */
            for (unsigned i = 0; i < k->n_t; i++)
               if (k->T[i].is_constant) {
                  free(k->T[i].data);
                  k->T[i].data = k->PT[i].data = NULL;
               }
      }
   }
   printf("loaded%s %d steps in %.0f ms\n", ref ? "" : " + compiled", 4 * L, now_ms() - tc);
   fflush(stdout);
   if (coef_check && !ref) {
      printf("coef-check: %ld jobs, %.1f MB of weights decoded from the NPU's buffers in %.0f ms: %s\n", ck_jobs,
             ck_bytes / 1e6, ck_ms, ck_bad ? "MISMATCH" : "all identical to the packs");
      fflush(stdout);
      if (ck_bad)
         return 5;
   }
   if (!ref) {
      c.pc = c.ps->context_create(c.ps, NULL, PIPE_CONTEXT_COMPUTE_ONLY);
      if (!c.pc) {
         fprintf(stderr, "context_create failed\n");
         return 3;
      }
   }

   /* buffers: x [T+1, D] (row 0 unused: position 0 lives in the .jbp0 file), q / k / v [T+1, heads, hd] */
   size_t imax = (size_t)(I > D ? I : D) * T;
   int nl = all || offset_test >= 0 ? T : 1;   /* --pair-test: --all for every token's logits */
   struct bufs b = {
      .x = calloc((size_t)(T + 1) * D, sizeof(float)),
      .a0 = malloc((size_t)(I > D ? I : D) * sizeof(float)),
      .q = malloc((size_t)(T + 1) * H * hd * sizeof(float)),
      .kk = malloc((size_t)(T + 1) * KV * hd * sizeof(float)),
      .vv = malloc((size_t)(T + 1) * KV * hd * sizeof(float)),
      .att = malloc((size_t)T * H * hd * sizeof(float)),
      .xf = malloc((size_t)nl * D * sizeof(float)),
      .lg = malloc((size_t)nl * V * sizeof(float)),
      .in = malloc(imax),
   };
   /* decode's GEMVs: int16 activations by default (135M: 56.9 -> 39.8 ms per token; teacher-forced logits vs float
    * activations KL 3e-8, top-1 100%, ppl 15.482 vs 15.481); JB_DECODE_Q16=0: float activations */
   int dec = generate || teacher || serve_sock || offset_test >= 0 || pair_test >= 0;
   if (dec && !(getenv("JB_DECODE_Q16") && !strcmp(getenv("JB_DECODE_Q16"), "0")))
      gemv_xq = malloc((size_t)(I > D ? I : D) * sizeof(int16_t));
   if (dec && decode_coef) {
      gemv_coef = 1;
      if (!gemv_xq)
         gemv_xq = malloc((size_t)(I > D ? I : D) * sizeof(int16_t));
   }
   /* --serve: one cache per slot (--slots N0,N1,..; default one of --ctx) */
   struct slot slots[8] = {0};
   int nslots = 0;
   if (serve_sock) {
      char tmp[128];
      snprintf(tmp, sizeof(tmp), "%s", slots_arg ? slots_arg : "");
      for (char *t = strtok(tmp, ","); t && nslots < 8; t = strtok(NULL, ","))
         slots[nslots++].cap = atoi(t);
      if (!nslots)
         slots[nslots++].cap = ctxn;
      for (int i = 0; i < nslots; i++)
         if (slots[i].cap < T + 1)
            slots[i].cap = T + 1;
      for (int i = 0; i < nlora; i++) {
         if (lora_slot[i] < 0 || lora_slot[i] >= nslots || slots[lora_slot[i]].lora) {
            fprintf(stderr, "--lora: slot %d does not exist or has an adapter already\n", lora_slot[i]);
            return 2;
         }
         slots[lora_slot[i]].lora = loras[i];
      }
   } else if (nlora)
      b.lora = loras[0];
   if (dec) {
      b.cap = serve_sock ? slots[0].cap : offset_test >= 0 ? offset_test + T + 1 :
              pair_test >= 0 ? pair_test + 2 * T + 1 : T + 1 + generate;
      /* JB_KV16=1: half-precision cache (half the attention's memory traffic; 135M teacher logits vs float KL 5e-7,
       * top-1 100%); default float (bit-identical), --serve: half unless JB_KV16=0 */
      b.kv16 = getenv("JB_KV16") ? atoi(getenv("JB_KV16")) > 0 : serve_sock != NULL;
      if (getenv("JB_KVQ") && atoi(getenv("JB_KVQ")) > 0) {   /* the k6v4 cache (2026-12-09, see the header) */
         if (hd != KVQ_HD) {
            fprintf(stderr, "JB_KVQ: needs head size %d (this model: %d)\n", KVQ_HD, hd);
            return 2;
         }
         b.kv16 = KVF_Q;
         b.W = getenv("JB_KVQ_W") ? atoi(getenv("JB_KVQ_W")) : 128;
         b.W = b.W < 0 ? 0 : b.W;
      }
      const size_t ringb = (size_t)L * KV * b.W * hd * 2;   /* k6v4 window, per side (0 without it) */
      if (serve_sock) {
         int maxcap = 0;
         for (int i = 0; i < nslots; i++) {
            size_t bytes = (size_t)L * slots[i].cap * KV * kv_rowb(b.kv16, 0, hd);
            size_t vbytes = (size_t)L * slots[i].cap * KV * kv_rowb(b.kv16, 1, hd);
            slots[i].kc = malloc(bytes);
            slots[i].vc = malloc(vbytes);
            slots[i].cid = malloc((size_t)slots[i].cap * sizeof(int32_t));
            slots[i].ncached = 0;
            if (!slots[i].kc || !slots[i].vc || !slots[i].cid) {
               fprintf(stderr, "slot %d: out of memory (%d positions)\n", i, slots[i].cap);
               return 2;
            }
            if (b.W) {
               slots[i].rk = malloc(ringb);
               slots[i].rv = malloc(ringb);
               slots[i].rpos = malloc((size_t)L * b.W * sizeof(int32_t));
               if (!slots[i].rk || !slots[i].rv || !slots[i].rpos) {
                  fprintf(stderr, "slot %d: out of memory (window)\n", i);
                  return 2;
               }
               for (int j = 0; j < L * b.W; j++)
                  slots[i].rpos[j] = -1;
            }
            bytes += vbytes;
            if (probe) {                           /* --probe: each position's state */
               slots[i].prec = malloc((size_t)slots[i].cap * D * sizeof(float));
               slots[i].pval = calloc(slots[i].cap, 1);
               if (!slots[i].prec || !slots[i].pval) {
                  fprintf(stderr, "slot %d: out of memory (probe states)\n", i);
                  return 2;
               }
               printf("slot %d: probe states %.1f MB\n", i, (double)slots[i].cap * D * sizeof(float) / 1e6);
            }
            maxcap = slots[i].cap > maxcap ? slots[i].cap : maxcap;
            if (b.kv16 == KVF_Q)
               printf("slot %d: %d positions, %.1f MB of k6v4 keys + values, window %d (%.1f MB)\n", i, slots[i].cap,
                      bytes / 1e6, b.W, 2.0 * ringb / 1e6);
            else
               printf("slot %d: %d positions, %.1f MB of keys + values\n", i, slots[i].cap, bytes / 1e6);
         }
         b.kc = slots[0].kc;
         b.vc = slots[0].vc;
         b.rk = slots[0].rk;
         b.rv = slots[0].rv;
         b.rpos = slots[0].rpos;
         b.cap = maxcap;                          /* for the scratch sizes below; chat_serve sets each slot's */
      } else {
         b.kc = malloc((size_t)L * b.cap * KV * kv_rowb(b.kv16, 0, hd));
         b.vc = malloc((size_t)L * b.cap * KV * kv_rowb(b.kv16, 1, hd));
         if (b.W) {
            b.rk = malloc(ringb);
            b.rv = malloc(ringb);
            b.rpos = malloc((size_t)L * b.W * sizeof(int32_t));
            for (int j = 0; b.rpos && j < L * b.W; j++)
               b.rpos[j] = -1;
         }
         if (b.kv16 == KVF_Q)
            printf("k6v4 cache: %d positions, %.1f MB, window %d (%.1f MB)\n", b.cap, (double)L * b.cap * KV *
                   (KVQ_KROW + KVQ_VROW) / 1e6, b.W, 2.0 * ringb / 1e6);
      }
      if (b.cap > T + 1) {                        /* offset chunks: keys / values of positions 0 .. p0+T */
         b.kk = realloc(b.kk, (size_t)b.cap * KV * hd * sizeof(float));
         b.vv = realloc(b.vv, (size_t)b.cap * KV * hd * sizeof(float));
      }
      if (serve_sock)
         lock_serve_memory(slots, nslots, (size_t)L * KV * kv_rowb(b.kv16, 0, hd), (size_t)L * KV * kv_rowb(b.kv16, 1, hd),
                           ringb, V, D, b.cap > T + 1 ? b.kk : NULL, b.cap > T + 1 ? b.vv : NULL,
                           (size_t)b.cap * KV * hd * sizeof(float));
      if (serve_sock)
         b.cap = slots[0].cap;
   }
   if (c.bench && !b.kc) {                        /* --glue-bench: the cache the chat has (fp16 unless JB_KV16=0), rows
                                                   * 0..bench_p0 zero: the glue's work, not the numbers, is measured */
      b.cap = bench_p0 + T + 1;
      b.kv16 = getenv("JB_KV16") ? atoi(getenv("JB_KV16")) > 0 : 1;
      if (getenv("JB_KVQ") && atoi(getenv("JB_KVQ")) > 0 && hd == KVQ_HD) {   /* k6v4: zero rows (scale 0), no window */
         b.kv16 = KVF_Q;
         b.W = 0;
      }
      b.kc = calloc((size_t)L * b.cap * KV, kv_rowb(b.kv16, 0, hd));
      b.vc = calloc((size_t)L * b.cap * KV, kv_rowb(b.kv16, 1, hd));
      b.kk = realloc(b.kk, (size_t)b.cap * KV * hd * sizeof(float));
      b.vv = realloc(b.vv, (size_t)b.cap * KV * hd * sizeof(float));
      printf("glue-bench: emulated NPU %.0f ms per chunk, chunk at p0 = %d, cache %s\n", glue_bench, bench_p0,
             b.kv16 == KVF_Q ? "k6v4" : b.kv16 ? "fp16" : "float");
   }
   struct model mdl = {
      .L = L, .D = D, .H = H, .KV = KV, .hd = hd, .I = I, .V = V, .qpow2 = qpow2, .bdown = bdown, .T = T, .eps = eps,
      .embed = embed, .Q = Q, .Hs = Hs, .normw = normw, .inv_freq = inv_freq, .rope = rope, .steps = steps,
   };
   if (serve_sock) {
      if (pair_serve) {                           /* the second chunk's buffers: keys / values for the largest slot */
         int maxcap = 0;
         for (int i = 0; i < nslots; i++)
            maxcap = slots[i].cap > maxcap ? slots[i].cap : maxcap;
         serve_pairing = pairing_new(&mdl, 1, maxcap);
         if (!serve_pairing) {
            fprintf(stderr, "--pair: out of memory\n");
            return 2;
         }
      }
      char be[64];
      snprintf(be, sizeof(be), "%s%s", ref ? "cpu" : offline ? "npu-fake" : "npu", gemv_coef ? "+coef" : "");
      return chat_serve(serve_sock, max_s, &c, &mdl, &b, be, pd, slots, nslots);
   }
   /* --offset-test P: decode positions 0..P+T (the reference), then the chunk at p0 = P (positions P+1..P+T, prefix
    * from decode's cache) and at p0 = 0 (positions 1..T), each chunk's T logits against decode's */
   if (offset_test >= 0) {
      int P = offset_test, S = P + T + 1;
      struct dbufs d = dbufs_new(&mdl);
      float *ref0 = malloc((size_t)T * V * sizeof(float)), *refP = malloc((size_t)T * V * sizeof(float));
      double tp[4] = {0}, g0 = now_ms();
      gemv_ms = 0;
      for (int pos = 0; pos < S; pos++) {
         float *o0 = pos >= 1 && pos <= T ? ref0 + (size_t)(pos - 1) * V : NULL;
         float *oP = pos >= P + 1 ? refP + (size_t)(pos - P - 1) * V : NULL;
         decode_step(&mdl, &b, &d, pos, tok[pos], oP ? oP : o0, tp);
         if (oP && o0)
            memcpy(o0, oP, (size_t)V * sizeof(float));
      }
      printf("offset-test: positions 0..%d decoded in %.0f ms (%.1f ms per token, kv16 %d)\n", S - 1, now_ms() - g0,
             (now_ms() - g0) / S, b.kv16);
      fflush(stdout);
      double tc8[8] = {0}, t1 = now_ms();
      int rc = chunk(&c, &mdl, &b, NULL, tok + P, T, 1, P, NULL, tc8);   /* first: it needs decode's rows 0..P */
      if (rc)
         return rc;
      char what[64];
      printf("offset-test: chunk at p0 = %d in %.0f ms (attention %.1f ms)\n", P, now_ms() - t1, tc8[3]);
      snprintf(what, sizeof(what), "chunk p0=%d", P);
      cmp_logits(what, b.lg, refP, T, V);
      char op[600];
      if (outp) {                                 /* --out BASE: both sides' logits [T, V] (e.g. with / without --lora) */
         snprintf(op, sizeof(op), "%.500s.decode-p%d.f32", outp, P);
         write_f32(op, refP, (size_t)T * V);
         snprintf(op, sizeof(op), "%.500s.chunk-p%d.f32", outp, P);
         write_f32(op, b.lg, (size_t)T * V);
      }
      memset(tc8, 0, sizeof(tc8));
      t1 = now_ms();
      rc = chunk(&c, &mdl, &b, NULL, tok, T, 1, 0, NULL, tc8);
      if (rc)
         return rc;
      printf("offset-test: chunk at p0 = 0 in %.0f ms (attention %.1f ms)\n", now_ms() - t1, tc8[3]);
      cmp_logits("chunk p0=0", b.lg, ref0, T, V);
      if (outp) {
         snprintf(op, sizeof(op), "%.500s.decode-p0.f32", outp);
         write_f32(op, ref0, (size_t)T * V);
         snprintf(op, sizeof(op), "%.500s.chunk-p0.f32", outp);
         write_f32(op, b.lg, (size_t)T * V);
      }
      return 0;
   }
   /* --pair-test P (2026-12-01): decode positions 0..P (the cached prefix); then, per repeat, chunk(A at p0 = P) and
    * chunk(B at P + T) one after the other, and the same two as chunk_pair(): the pair's logits (hashes) and cache rows
    * P+1..P+2T must be bit-identical to the serial run's. Those rows and the logits are poisoned before each run, so B
    * only passes if the pair stored A's keys / values before B read them. */
   if (pair_test >= 0) {
      int P = pair_test;
      struct dbufs d = dbufs_new(&mdl);
      double tq[4] = {0}, g0 = now_ms();
      gemv_ms = 0;
      for (int pos = 0; pos <= P; pos++)
         decode_step(&mdl, &b, &d, pos, tok[pos], NULL, tq);
      printf("pair-test: positions 0..%d decoded in %.0f ms (kv16 %d); chunks at p0 = %d and %d, %d logits row%s each\n",
             P, now_ms() - g0, b.kv16, P, P + T, nl, nl > 1 ? "s" : "");
      struct pairing *pg = pairing_new(&mdl, nl, b.cap);
      if (!pg) {
         fprintf(stderr, "pair-test: out of memory\n");
         return 2;
      }
      pairing_share(pg, &b);
      struct bufs b2 = pg->b;                     /* B: its own activations, the same cache */
      int8_t *obA = pg->oa, *obB = pg->ob;
      const int r0 = nl > 1 ? 1 : 0;
      const size_t lgb = (size_t)nl * V * sizeof(float);
      /* k6v4 (2026-12-09): the window after the prefix, restored before each run (poisoning the rows cannot undo what
       * a run evicted from it) and hashed after each (the pair must leave the same window) */
      const size_t wnb = b.kv16 == KVF_Q && b.W ? (size_t)L * KV * b.W * hd * 2 : 0, wpb = (size_t)L * b.W * 4;
      void *w0k = wnb ? malloc(wnb) : NULL, *w0v = wnb ? malloc(wnb) : NULL, *w0p = wnb ? malloc(wpb) : NULL;
      if (wnb) {
         memcpy(w0k, b.rk, wnb);
         memcpy(w0v, b.rv, wnb);
         memcpy(w0p, b.rpos, wpb);
      }
      int fails = 0;
      for (int rep = 0; rep < repeat; rep++) {
         double tA[8] = {0}, tB[8] = {0}, pA[8] = {0}, pB[8] = {0};
         if (wnb) {
            memcpy(b.rk, w0k, wnb);
            memcpy(b.rv, w0v, wnb);
            memcpy(b.rpos, w0p, wpb);
         }
         kv_rows(&b, L, KV, hd, P + 1, 2 * T, 1);
         memset(b.lg, 0xff, lgb);
         memset(b2.lg, 0xff, lgb);
         double t0 = now_ms();
         int rc = chunk(&c, &mdl, &b, NULL, tok + P, nl, r0, P, NULL, tA);
         if (!rc)
            rc = chunk(&c, &mdl, &b2, NULL, tok + P + T, nl, r0, P + T, NULL, tB);
         if (rc)
            return rc;
         double ws = now_ms() - t0;
         uint64_t sA = fnv64(b.lg, lgb), sB = fnv64(b2.lg, lgb), sK = kv_rows(&b, L, KV, hd, P + 1, 2 * T, 0);
         if (wnb)
            sK ^= fnv64(b.rk, wnb) ^ (fnv64(b.rv, wnb) * 3) ^ (fnv64(b.rpos, wpb) * 5);
         int argA = argmax_f32(b.lg + (size_t)(nl - 1) * V, V), argB = argmax_f32(b2.lg + (size_t)(nl - 1) * V, V);

         if (wnb) {
            memcpy(b.rk, w0k, wnb);
            memcpy(b.rv, w0v, wnb);
            memcpy(b.rpos, w0p, wpb);
         }
         kv_rows(&b, L, KV, hd, P + 1, 2 * T, 1);
         memset(b.lg, 0xff, lgb);
         memset(b2.lg, 0xff, lgb);
         struct strm A = {.b = &b, .ids = tok + P, .nl = nl, .r0 = r0, .p0 = P, .tp = pA, .ob = obA};
         struct strm B = {.b = &b2, .ids = tok + P + T, .nl = nl, .r0 = r0, .p0 = P + T, .tp = pB, .ob = obB};
         t0 = now_ms();
         rc = chunk_pair(&c, &mdl, &A, &B);
         if (rc)
            return rc;
         double wp = now_ms() - t0;
         uint64_t qA = fnv64(b.lg, lgb), qB = fnv64(b2.lg, lgb), qK = kv_rows(&b, L, KV, hd, P + 1, 2 * T, 0);
         if (wnb)
            qK ^= fnv64(b.rk, wnb) ^ (fnv64(b.rv, wnb) * 3) ^ (fnv64(b.rpos, wpb) * 5);
         int same = qA == sA && qB == sB && qK == sK;
         double gs = 0, gp = 0;
         for (int k = 0; k < 8; k++) {
            gs += tA[k] + tB[k];
            gp += pA[k] + pB[k];
         }
         double wait = A.t_wait + B.t_wait, ro = A.t_ro + B.t_ro, inv = A.t_inv + B.t_inv;
         printf("pair %d/%d: serial %.1f ms (glue %.1f), paired %.1f ms (glue %.1f, NPU wait %.1f, read-out %.1f, "
                "submit %.1f) = %.2fx; logits A %016llx B %016llx, cache rows %016llx: %s; argmax %d / %d\n",
                rep + 1, repeat, ws, gs, wp, gp, wait, ro, inv, ws / wp, (unsigned long long)qA, (unsigned long long)qB,
                (unsigned long long)qK, same ? "IDENTICAL to serial" : "DIFFERENT from serial", argA, argB);
         printf("{\"rep\": %d, \"serial_ms\": %.1f, \"pair_ms\": %.1f, \"speedup\": %.3f, \"glue_serial_ms\": %.1f, "
                "\"glue_pair_ms\": %.1f, \"wait_ms\": %.1f, \"readout_ms\": %.1f, \"submit_ms\": %.1f, \"identical\": %s, "
                "\"logits_a\": \"%016llx\", \"logits_b\": \"%016llx\", \"cache\": \"%016llx\", \"total_ms\": %.1f}\n",
                rep, ws, wp, ws / wp, gs, gp, wait, ro, inv, same ? "true" : "false", (unsigned long long)qA,
                (unsigned long long)qB, (unsigned long long)qK, now_ms() - t_start);
         fflush(stdout);
         if (!same) {
            if (qA != sA)
               printf("pair-test: A's logits differ (serial %016llx)\n", (unsigned long long)sA);
            if (qB != sB)
               printf("pair-test: B's logits differ (serial %016llx)\n", (unsigned long long)sB);
            if (qK != sK)
               printf("pair-test: cache rows differ (serial %016llx)\n", (unsigned long long)sK);
            fails++;
            break;
         }
      }
      return fails ? 4 : 0;
   }
   /* --repeat N: the same chunk N times in this process (steady state: the first pays page-ins of the mapped
    * embeddings and first touches of the NPU buffers); every repeat's logits must equal the first's */
   float *lg0 = repeat > 1 ? malloc((size_t)nl * V * sizeof(float)) : NULL;
   for (int rep = 0; rep < repeat; rep++) {
      double tp[8] = {0};
      for (int p = 0; p < 4 * L; p++)
         steps[p].t_npu = steps[p].t_ro = 0;
      double t0 = now_ms();
      int rc = chunk(&c, &mdl, &b, bench_p0 ? NULL : &pr, ids, nl, 0, bench_p0, rep == 0 ? dump : NULL, tp);
      if (rc)
         return rc;
      double wall = now_ms() - t0;
      double npu = 0, ro = 0;
      for (int p = 0; p < 4 * L; p++) {
         npu += steps[p].t_npu;
         ro += steps[p].t_ro;
      }
      const float *lg = b.lg;
      int best = 0;
      for (int v = 1; v < V; v++)
         if (lg[(size_t)(nl - 1) * V + v] > lg[(size_t)(nl - 1) * V + best])
            best = v;
      char same[64] = "", tag[24] = "";
      if (repeat > 1)
         snprintf(tag, sizeof(tag), " %d/%d", rep + 1, repeat);
      if (lg0 && rep == 0)
         memcpy(lg0, lg, (size_t)nl * V * sizeof(float));
      else if (lg0)
         snprintf(same, sizeof(same), "; logits %s repeat 0",
                  memcmp(lg0, lg, (size_t)nl * V * sizeof(float)) ? "DIFFER FROM" : "identical to");
      printf("chunk%s: %.1f ms = steps %.1f (%s; read-out %.1f) + glue: embed %.1f, norm+quant %.1f, qkv+rope %.1f, "
             "attention %.1f, quantize %.1f, scatter %.1f, ffn %.1f, head %.1f ms; last token's argmax %d%s\n",
             tag, wall, npu, ref ? "CPU reference" : "NPU incl. submit", ro, tp[0], tp[1],
             tp[2], tp[3], tp[4], tp[5], tp[6], tp[7], best, same);
      printf("{\"rep\": %d, \"wall_ms\": %.1f, \"steps_ms\": %.1f, \"readout_ms\": %.1f, \"glue_ms\": %.1f, "
             "\"head_ms\": %.1f, \"argmax\": %d, \"same_as_rep0\": %s, \"total_ms\": %.1f}\n", rep, wall, npu, ro,
             wall - npu, tp[7], best, !lg0 || rep == 0 || !memcmp(lg0, lg, (size_t)nl * V * sizeof(float)) ? "true" :
             "false", now_ms() - t_start);
      fflush(stdout);
      if (lg0 && rep > 0 && memcmp(lg0, lg, (size_t)nl * V * sizeof(float)))
         return 4;
   }
   if (outp)
      write_f32(outp, b.lg, (size_t)nl * V);
   if (generate) {
      struct dbufs d = dbufs_new(&mdl);
      float *lgd = malloc((size_t)V * sizeof(float));
      int next = argmax_f32(b.lg + (size_t)(nl - 1) * V, V);
      double tp[4] = {0}, g0 = now_ms();
      gemv_ms = 0;
      printf("generated:");
      for (int i = 0; i < generate; i++) {
         printf(" %d", next);
         fflush(stdout);
         decode_step(&mdl, &b, &d, T + 1 + i, next, lgd, tp);
         next = argmax_f32(lgd, V);
      }
      double gms = now_ms() - g0;
      printf("\ndecode: %d tokens in %.1f ms = %.1f ms per token (%.2f tok/s): linear+glue %.1f (GEMVs %.1f), "
             "attention %.1f, head %.1f ms per token\n", generate, gms, gms / generate, 1e3 * generate / gms,
             tp[0] / generate, gemv_ms / generate, tp[1] / generate, tp[2] / generate);
      printf("{\"generate\": %d, \"decode_ms_per_token\": %.2f, \"next\": %d}\n", generate, gms / generate, next);
   }
   if (teacher) {
      struct dbufs d = dbufs_new(&mdl);
      float *lt = malloc((size_t)T * V * sizeof(float));
      double tp[4] = {0}, g0 = now_ms();
      decode_step(&mdl, &b, &d, 0, ids[0], NULL, tp);
      double ek = 0, ev = 0, mk = 0, mv = 0;
      const float *k0 = need(&pr, "k0.0", 0), *v0 = need(&pr, "v0.0", 0);
      for (int i = 0; i < KV * hd; i++) {
         ek = fmax(ek, fabs(kv_get(&b, 0, 0, 0, i / hd, i % hd, KV, hd) - k0[i]));
         ev = fmax(ev, fabs(kv_get(&b, 1, 0, 0, i / hd, i % hd, KV, hd) - v0[i]));
         mk = fmax(mk, fabs(k0[i]));
         mv = fmax(mv, fabs(v0[i]));
      }
      printf("teacher: position 0 K / V of layer 0 vs the prompt file: max |diff| %.3g / %.3g (rel %.2e / %.2e)\n",
             ek, ev, ek / mk, ev / mv);
      for (int p = 1; p <= T; p++)
         decode_step(&mdl, &b, &d, p, ids[p], lt + (size_t)(p - 1) * V, tp);
      double gms = now_ms() - g0;
      write_f32(teacher, lt, (size_t)T * V);
      printf("teacher: positions 0..%d decoded in %.1f ms (%.1f ms per token), logits of 1..%d -> %s\n", T, gms,
             gms / (T + 1), T, teacher);
   }
   (void)jb_engine_main;
   return 0;
}
