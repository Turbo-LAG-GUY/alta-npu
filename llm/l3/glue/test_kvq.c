/*
 * test_kvq.c (2026-12-09, CPU only): checks of jb_kvq.c (the k6v4 cache) without the engine.
 *   test_kvq encode IN.f32 N L KV OUT   vectors IN [N, 64] (row r: layer (r / KV) % L, KV head r % KV), each encoded as
 *                                       a key and as a value: OUT = per vector 50 + 34 row bytes, then 64 + 64 decoded
 *                                       floats (glue/test_kvq.py compares them with the numpy simulation's quantizer)
 *   test_kvq bench S W                  decode attention time per token, 1.7B shapes: half cache vs k6v4
 *   test_kvq self                       decode attention vs a double reference, the ring's bookkeeping, and the
 *                                       chunk path's row decode vs jbg_kvq_decode; prints PASS / FAIL
 * Build: gcc -O2 -mcpu=cortex-a73 -fopenmp -o test_kvq test_kvq.c -lm   (from llm/l3/glue)
 */
#include "jb_glue.c"

static uint64_t rs = 12345;
static double
urand(void)
{
   rs = kvq_splitmix(rs);
   return (rs >> 11) * (1.0 / 9007199254740992.0);
}
static double
nrand(void)
{
   double u = urand(), v = urand();
   return sqrt(-2 * log(u + 1e-300)) * cos(2 * M_PI * v);
}

static int fails;
static void
check(const char *what, int ok, double val)
{
   printf("%-58s %s (%.3g)\n", what, ok ? "PASS" : "FAIL", val);
   fails += !ok;
}

/* exact attention of one head over rows given as floats */
static void
ref_attn(const float *q, const float *K, const float *V, int S, double *o)
{
   double *p = malloc(S * sizeof(double)), mx = -1e300, sum = 0;
   for (int t = 0; t < S; t++) {
      double d = 0;
      for (int i = 0; i < 64; i++)
         d += (double)q[i] * K[(size_t)t * 64 + i];
      p[t] = d / 8;
      mx = p[t] > mx ? p[t] : mx;
   }
   for (int t = 0; t < S; t++)
      sum += p[t] = exp(p[t] - mx);
   for (int i = 0; i < 64; i++) {
      double a = 0;
      for (int t = 0; t < S; t++)
         a += p[t] * V[(size_t)t * 64 + i];
      o[i] = a / sum;
   }
   free(p);
}

static int
selftest(void)
{
   const int KV = 3, H = 9, cap = 700, W = 128, L = 2, hd = 64;
   const int l = 1;
   int okc = 1;                                        /* decode attention's 2-plane lookups need halves */
   for (int c = 0; c < 64; c++)
      okc &= (float)(__fp16)kvq_cb6[c] == kvq_cb6[c] && kvq_cb6[c] == -kvq_cb6[63 - c] &&
             (c >= 16 || ((float)(__fp16)kvq_cb4[c] == kvq_cb4[c] && kvq_cb4[c] == -kvq_cb4[15 - c]));
   check("codebooks: every centroid a half, symmetric", okc, 0);
   for (int c = 0; c < 64; c++) {                      /* the byte planes = the halves' bytes */
      __fp16 h6 = (__fp16)kvq_cb6[c], h4 = (__fp16)kvq_cb4[c & 15];
      uint16_t u6, u4;
      memcpy(&u6, &h6, 2);
      memcpy(&u4, &h4, 2);
      okc &= kvq_pl6[0][c] == (u6 & 255) && kvq_pl6[1][c] == u6 >> 8 && kvq_pl4[0][c & 15] == (u4 & 255) &&
             kvq_pl4[1][c & 15] == u4 >> 8;
   }
   check("codebook byte planes = the halves' bytes", okc, 0);
   for (int c = 0; c < 63; c++)                        /* the encoder's midpoints */
      okc &= (double)kvq_mid6[c] == 0.5 * ((double)kvq_cb6[c] + kvq_cb6[c + 1]) &&
             (c >= 15 || (double)kvq_mid4[c] == 0.5 * ((double)kvq_cb4[c] + kvq_cb4[c + 1]));
   check("midpoint tables = (cb[k] + cb[k+1]) / 2 exactly", okc, 0);
   {                                                   /* the bucketed code = a plain search, at every edge case */
      long bad = 0, n = 0;
      for (int side = 0; side < 2; side++) {
         const float *mid = side ? kvq_mid4 : kvq_mid6;
         int nm = side ? 15 : 63;
         double pts[2200];
         int np = 0;
         for (int k = 0; k < nm; k++)
            pts[np++] = mid[k];
         for (int j = 0; j <= KVQ_NB; j++)
            pts[np++] = -1.0 + (double)j / 256;
         for (int i = 0; i < np; i++)
            for (int d = -2; d <= 2; d++) {
               double u = pts[i];
               for (int e = 0; e < (d < 0 ? -d : d); e++)
                  u = nextafter(u, d < 0 ? -2.0 : 2.0);
               int want = 0;
               while (want < nm && (double)mid[want] < u)
                  want++;
               bad += (side ? kvq_code4(u) : kvq_code6(u)) != want;
               n++;
            }
         for (int i = 0; i < 200000; i++) {
            double u = 2.0 * nrand() / 10.0;
            u = u < -1 ? -1 : u > 1 ? 1 : u;
            int want = 0;
            while (want < nm && (double)mid[want] < u)
               want++;
            bad += (side ? kvq_code4(u) : kvq_code6(u)) != want;
            n++;
         }
      }
      check("bucketed codes = search (midpoints, bucket edges +-2 ulp, 400k random)", bad == 0, (double)bad);
   }
   uint8_t *kq = calloc((size_t)L * KV * cap, KVQ_KROW), *vq = calloc((size_t)L * KV * cap, KVQ_VROW);
   uint16_t *rk = calloc((size_t)L * KV * W * hd, 2), *rv = calloc((size_t)L * KV * W * hd, 2);
   int32_t rpos[128];
   for (int i = 0; i < W; i++)
      rpos[i] = -1;
   float *src = malloc((size_t)cap * KV * hd * sizeof(float));
   for (size_t i = 0; i < (size_t)cap * KV * hd; i++)
      src[i] = (float)(nrand() * ((i % 64) == 5 ? 8.0 : 1.0));   /* an outlier channel, like real keys */
   uint8_t *kql = kq + (size_t)l * KV * cap * KVQ_KROW, *vql = vq + (size_t)l * KV * cap * KVQ_VROW;
   uint16_t *rkl = rk + (size_t)l * KV * W * hd, *rvl = rv + (size_t)l * KV * W * hd;

   /* 1. store 600 rows as one chunk of 256 real + padding, then decode steps: ring = the newest real rows */
   jbg_kvq_store(kql, rkl, rpos, W, src, 0, 300, 300, KV, hd, cap, l, 0);
   jbg_kvq_store(vql, rvl, rpos, W, src, 0, 300, 300, KV, hd, cap, l, 1);
   jbg_kvq_store(kql, rkl, rpos, W, src + (size_t)300 * KV * hd, 300, 256, 200, KV, hd, cap, l, 0);
   jbg_kvq_store(vql, rvl, rpos, W, src + (size_t)300 * KV * hd, 300, 256, 200, KV, hd, cap, l, 1);
   int ok = 1;
   for (int p = 0; p < 556; p++) {
      int inring = rpos[p % W] == p, want = p >= 372 && p < 500;       /* real rows 300..499: the last 128 */
      ok &= inring == want;
   }
   check("ring holds the newest 128 real rows (padding rows left out)", ok, 0);
   /* decode steps 500..599 overwrite the padding rows one by one */
   for (int p = 500; p < 600; p++) {
      jbg_kvq_store(kql, rkl, rpos, W, src + (size_t)p * KV * hd, p, 1, 1, KV, hd, cap, l, 0);
      jbg_kvq_store(vql, rvl, rpos, W, src + (size_t)p * KV * hd, p, 1, 1, KV, hd, cap, l, 1);
   }
   ok = 1;
   for (int p = 0; p < 600; p++)
      ok &= (rpos[p % W] == p) == (p >= 472);
   check("after 100 decode steps: ring = positions 472..599", ok, 0);

   /* 2. decode attention vs a double reference on the same decoded rows (ring rows: the halves) */
   struct jbg_kvq_layer ql = {kql, vql, rkl, rvl, rpos, W, l};
   float *q = malloc((size_t)H * hd * sizeof(float)), *out = malloc((size_t)H * hd * sizeof(float));
   for (int i = 0; i < H * hd; i++)
      q[i] = (float)(nrand() * 1.5);
   const int S = 600;
   jbg_kvq_attn_decode(q, &ql, out, S, H, KV, cap);
   float *K = malloc((size_t)S * 64 * sizeof(float)), *V = malloc((size_t)S * 64 * sizeof(float));
   double maxerr = 0, o[64];
   for (int h = 0; h < H; h++) {
      int kh = h / (H / KV);
      for (int t = 0; t < S; t++) {
         jbg_kvq_row(&ql, cap, kh, t, 0, hd, K + (size_t)t * 64);
         jbg_kvq_row(&ql, cap, kh, t, 1, hd, V + (size_t)t * 64);
      }
      ref_attn(q + (size_t)h * 64, K, V, S, o);
      for (int i = 0; i < 64; i++)
         maxerr = fmax(maxerr, fabs(o[i] - out[(size_t)h * 64 + i]));
   }
   check("decode attention vs double reference (max |diff|)", maxerr < 2e-5, maxerr);

   /* 3. ring rows are the exact halves of the source; code rows decode like jbg_kvq_decode */
   float r[64], r2[64];
   jbg_kvq_row(&ql, cap, 2, 599, 0, hd, r);
   maxerr = 0;
   for (int i = 0; i < 64; i++)
      maxerr = fmax(maxerr, fabs(r[i] - (float)(__fp16)src[((size_t)599 * KV + 2) * hd + i]));
   check("ring row = the half of the stored key", maxerr == 0, maxerr);
   jbg_kvq_row(&ql, cap, 1, 10, 1, hd, r);
   jbg_kvq_decode(vql + ((size_t)1 * cap + 10) * KVQ_VROW, jbg_kvq_signs(l, 1, 1), 1, r2);
   check("code row via jbg_kvq_row = jbg_kvq_decode", !memcmp(r, r2, sizeof(r)), 0);

   /* 4. quantization error per vector (relative): keys ~ sqrt(.0006), values ~ sqrt(.0092) */
   double ek = 0, ev = 0, nn = 0;
   for (int t = 0; t < 300; t++)
      for (int kh = 0; kh < KV; kh++) {
         const float *x = src + ((size_t)t * KV + kh) * hd;
         jbg_kvq_decode(kql + ((size_t)kh * cap + t) * KVQ_KROW, jbg_kvq_signs(l, kh, 0), 0, r);
         jbg_kvq_decode(vql + ((size_t)kh * cap + t) * KVQ_VROW, jbg_kvq_signs(l, kh, 1), 1, r2);
         for (int i = 0; i < 64; i++) {
            ek += (r[i] - x[i]) * (r[i] - x[i]);
            ev += (r2[i] - x[i]) * (r2[i] - x[i]);
            nn += (double)x[i] * x[i];
         }
      }
   check("key relative MSE (6 bits, ~6e-4)", ek / nn < 1e-3, ek / nn);
   check("value relative MSE (4 bits, ~9e-3)", ev / nn < 1.3e-2, ev / nn);

   /* 5. the chunk path: jbg_attention_c with f16 = 2 = the same call on a float cache of the decoded rows */
   const int T = 40, npre = 560, Sc = npre + T;
   float *qc = malloc((size_t)T * H * hd * sizeof(float)), *kk = malloc((size_t)Sc * KV * hd * sizeof(float));
   float *vv = malloc((size_t)Sc * KV * hd * sizeof(float));
   float *kf = malloc((size_t)KV * cap * hd * sizeof(float)), *vf = malloc((size_t)KV * cap * hd * sizeof(float));
   float *o1 = malloc((size_t)T * H * hd * sizeof(float)), *o2 = malloc((size_t)T * H * hd * sizeof(float));
   for (size_t i = 0; i < (size_t)T * H * hd; i++)
      qc[i] = (float)nrand();
   for (size_t i = 0; i < (size_t)Sc * KV * hd; i++) {
      kk[i] = (float)nrand();
      vv[i] = (float)nrand();
   }
   for (int kh = 0; kh < KV; kh++)
      for (int t = 0; t < npre; t++) {
         jbg_kvq_row(&ql, cap, kh, t, 0, hd, kf + ((size_t)kh * cap + t) * hd);
         jbg_kvq_row(&ql, cap, kh, t, 1, hd, vf + ((size_t)kh * cap + t) * hd);
      }
   jbg_attention_c(qc, kk, vv, o1, T, Sc, npre, H, KV, hd, &ql, NULL, cap, 2, npre);
   jbg_attention_c(qc, kk, vv, o2, T, Sc, npre, H, KV, hd, kf, vf, cap, 0, npre);
   check("chunk attention: k6v4 = float cache of the decoded rows (bits)",
         !memcmp(o1, o2, (size_t)T * H * hd * sizeof(float)), 0);

   /* 6. a rewrite of positions 400..409 that does not reach the ring drops their entries (stale halves) */
   int before = rpos[(472) % W];
   jbg_kvq_store(kql, rkl, rpos, W, src, 470, 10, 0, KV, hd, cap, l, 0);
   ok = rpos[472 % W] == -1 && rpos[479 % W] == -1 && rpos[480 % W] == 480 && before == 472;
   check("rewrite without ring: the entries of those positions dropped", ok, 0);

   printf("%s\n", fails ? "FAIL" : "PASS");
   return fails != 0;
}

/* decode attention time per token at the 1.7B's shapes (24 layers, 32 heads = 32 KV heads, 64): the half cache
 * (jbg_attn_decode_hm) vs k6v4 with a window of W, S cached positions, each layer its own buffers (DRAM traffic) */
static int
bench(int S, int W, int reps)
{
   const int L = 24, H = 32, KV = 32, hd = 64, cap = S;
   uint16_t **kh = malloc(L * sizeof(void *)), **vh = malloc(L * sizeof(void *));
   uint8_t **kq = malloc(L * sizeof(void *)), **vq = malloc(L * sizeof(void *));
   uint16_t **rk = malloc(L * sizeof(void *)), **rv = malloc(L * sizeof(void *));
   int32_t *rpos = malloc((W ? W : 1) * sizeof(int32_t));
   float *row = malloc((size_t)cap * KV * hd * sizeof(float)), *q = malloc(H * hd * sizeof(float));
   float *out = malloc(H * hd * sizeof(float));
   for (size_t i = 0; i < (size_t)cap * KV * hd; i++)
      row[i] = (float)nrand();
   for (int i = 0; i < H * hd; i++)
      q[i] = (float)nrand();
   for (int i = 0; i < (W ? W : 1); i++)
      rpos[i] = -1;
   for (int l = 0; l < L; l++) {
      kh[l] = malloc((size_t)KV * cap * hd * 2);
      vh[l] = malloc((size_t)KV * cap * hd * 2);
      kq[l] = malloc((size_t)KV * cap * KVQ_KROW);
      vq[l] = malloc((size_t)KV * cap * KVQ_VROW);
      rk[l] = W ? malloc((size_t)KV * W * hd * 2) : NULL;
      rv[l] = W ? malloc((size_t)KV * W * hd * 2) : NULL;
      jbg_kv_store(kh[l], row, 0, cap, KV, hd, cap, 1);
      jbg_kv_store(vh[l], row, 0, cap, KV, hd, cap, 1);
      jbg_kvq_store(kq[l], rk[l], rpos, W, row, 0, cap, cap, KV, hd, cap, l, 0);
      jbg_kvq_store(vq[l], rv[l], rpos, W, row, 0, cap, cap, KV, hd, cap, l, 1);
   }
   double best_h = 1e9, best_q = 1e9;
   for (int r = 0; r < reps; r++) {
      double t0 = now_s();
      for (int l = 0; l < L; l++)
         jbg_attn_decode_hm(q, kh[l], vh[l], out, S, H, KV, hd, cap, 1);
      double t1 = now_s();
      for (int l = 0; l < L; l++) {
         struct jbg_kvq_layer ql = {kq[l], vq[l], rk[l], rv[l], rpos, W, l};
         jbg_kvq_attn_decode(q, &ql, out, S, H, KV, cap);
      }
      double t2 = now_s();
      best_h = fmin(best_h, t1 - t0);
      best_q = fmin(best_q, t2 - t1);
   }
   printf("decode attention, 24 layers x 32 heads, S = %d: half cache %.1f ms (%.0f MB read), k6v4 W = %d %.1f ms "
          "(%.0f MB read), best of %d\n", S, best_h * 1e3, (double)L * KV * S * hd * 4 / 1e6, W, best_q * 1e3,
          (double)L * KV * ((size_t)(S > W ? S - W : 0) * (KVQ_KROW + KVQ_VROW) + (size_t)(S < W ? S : W) * hd * 4)
          / 1e6, reps);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "self"))
      return selftest();
   if (argc == 4 && !strcmp(argv[1], "bench"))
      return bench(atoi(argv[2]), atoi(argv[3]), 5);
   if (argc == 7 && !strcmp(argv[1], "encode")) {
      int N = atoi(argv[3]), L = atoi(argv[4]), KV = atoi(argv[5]);
      float *x = malloc((size_t)N * 64 * sizeof(float));
      FILE *f = fopen(argv[2], "rb");
      if (!f || fread(x, sizeof(float), (size_t)N * 64, f) != (size_t)N * 64)
         return 2;
      fclose(f);
      FILE *o = fopen(argv[6], "wb");
      for (int r = 0; r < N; r++) {
         int l = (r / KV) % L, kh = r % KV;
         uint8_t kr[KVQ_KROW], vr[KVQ_VROW];
         float dk[64], dv[64];
         jbg_kvq_encode(x + (size_t)r * 64, jbg_kvq_signs(l, kh, 0), 0, kr);
         jbg_kvq_encode(x + (size_t)r * 64, jbg_kvq_signs(l, kh, 1), 1, vr);
         jbg_kvq_decode(kr, jbg_kvq_signs(l, kh, 0), 0, dk);
         jbg_kvq_decode(vr, jbg_kvq_signs(l, kh, 1), 1, dv);
         fwrite(kr, 1, KVQ_KROW, o);
         fwrite(vr, 1, KVQ_VROW, o);
         fwrite(dk, 4, 64, o);
         fwrite(dv, 4, 64, o);
      }
      fclose(o);
      return 0;
   }
   fprintf(stderr, "usage: test_kvq self | encode IN.f32 N L KV OUT\n");
   return 2;
}
