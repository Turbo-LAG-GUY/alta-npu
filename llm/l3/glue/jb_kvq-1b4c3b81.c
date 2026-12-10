/*
 * jb_kvq.c (2026-12-09, LLM engine; included by jb_glue.c): the compressed decode KV cache "k6v4" (TurboQuant-style),
 * step 2 of ~/Documents/AI_Projects/npu-llm/runs/kvq-20261209/README.md (step 1 = llm/ref/kv_turboquant.py, the numpy
 * simulation that picked the format: tq6n/tq4n+r128, KL 0.0011-0.004 vs an fp32 cache on the 1.7B, 3.05x smaller).
 *
 * Every cached key / value vector (head size 64) is stored as
 *   rotation   y = H (s o x) / 8: a 64-point Walsh-Hadamard transform after random signs s, one 64-bit sign mask per
 *              (layer, KV head, side) from splitmix64 (jbg_kvq_signs): the coordinates of y / |y| then follow the
 *              coordinate law of a random unit vector, whatever x looks like
 *   codes      each coordinate of y / |y| -> the nearest centroid of a Lloyd-Max codebook for that law (d = 64): keys
 *              6 bits (64 levels), values 4 bits (16 levels); nearest = the number of midpoints below it (numpy's
 *              searchsorted(midpoints, u), side left)
 *   scale      one IEEE half per vector, norm-corrected: |y| / |c(codes)|, so the decoded vector has x's length
 * Row layout (positions contiguous per KV head, like the half cache: layer base [KV][cap][row]):
 *   keys   50 bytes: 48 bytes of 6-bit codes, then the half scale. Bytes 3j .. 3j+2 hold the codes of elements j,
 *          16+j, 32+j, 48+j (j = 0..15), so vld3q_u8 + shifts give the four blocks of 16 in element order
 *   values 34 bytes: 32 bytes of 4-bit codes (byte j: element j low nibble, element 32+j high), then the scale
 * Recent window (W > 0): the newest W real positions are also kept as IEEE half in the original basis, in a ring
 * [KV][W][hd] per layer; that layer's rpos[W] says which position each ring entry holds (-1: none). A row is read
 * from the ring when rpos[s % W] == s, else from its codes. Writers keep that exact: every store rewrites or drops
 * (rpos = -1) the ring entries of the positions it writes, and only real positions (not a chunk's padding rows past
 * the prompt) enter the ring. One rpos per layer (not one for all): a layer's window then changes only at that layer's
 * own stores, so two chunks in flight at different layers (chunk_pair) read exactly what they read one after the
 * other, and every layer of a position reads the same representation.
 * Decode attention: q is rotated once per head (keys' signs), scores against the codes' centroids x scale; values are
 * summed in the rotated basis and turned back once per head (values' signs); ring rows in the original basis. The
 * centroids come from NEON table lookups on the codebooks' 2 byte planes (they are halves: exact, no scalar gathers);
 * the transform runs in registers (the same roundings as a scalar butterfly network).
 * Prompt chunks: the cached rows are decoded back to float (jbg_kvq_row) where jbg_attention_c widened the halves.
 */

#define KVQ_HD 64
#define KVQ_KROW 50
#define KVQ_VROW 34
#define KVQ_VERSION 1                       /* codebooks + sign generator + row layout; in SAVE files */

/* Lloyd-Max centroids for one coordinate of a uniform random unit vector in R^64 (density ~ (1 - t^2)^30.5), from
 * llm/ref/kv_turboquant.py lloyd_max(64, b) (400001-point grid), made exactly symmetric (the solver's grid noise,
 * <= 5e-6, removed) and rounded to IEEE half: every centroid is a half, so decode attention looks them up as 2 byte
 * planes (kvq_pl6 / kvq_pl4) and still gets the same floats as everywhere else. They moved <= 1.1e-4 from the solver's
 * (<= 0.7% of a cell: MSE unchanged). glue/test_kvq.py builds the same tables. */
static const float kvq_cb6[64] = {
   -0.440429688f, -0.385253906f, -0.349121094f, -0.321289062f, -0.298095703f, -0.278076172f, -0.260009766f,
   -0.243896484f, -0.229003906f, -0.215087891f, -0.202026367f, -0.189697266f, -0.177978516f, -0.166625977f,
   -0.155883789f, -0.145385742f, -0.135253906f, -0.125488281f, -0.115844727f, -0.106506348f, -0.0973510742f,
   -0.0883178711f, -0.0795288086f, -0.0708007812f, -0.0621948242f, -0.0537109375f, -0.0452880859f, -0.0369567871f,
   -0.0286865234f, -0.0204467773f, -0.0122528076f, -0.00408172607f, 0.00408172607f, 0.0122528076f, 0.0204467773f,
   0.0286865234f, 0.0369567871f, 0.0452880859f, 0.0537109375f, 0.0621948242f, 0.0708007812f, 0.0795288086f,
   0.0883178711f, 0.0973510742f, 0.106506348f, 0.115844727f, 0.125488281f, 0.135253906f, 0.145385742f, 0.155883789f,
   0.166625977f, 0.177978516f, 0.189697266f, 0.202026367f, 0.215087891f, 0.229003906f, 0.243896484f, 0.260009766f,
   0.278076172f, 0.298095703f, 0.321289062f, 0.349121094f, 0.385253906f, 0.440429688f,
};
static const float kvq_cb4[16] = {
   -0.330810547f, -0.252929688f, -0.198852539f, -0.154907227f, -0.116455078f, -0.081237793f, -0.0480651855f,
   -0.0158996582f, 0.0158996582f, 0.0480651855f, 0.081237793f, 0.116455078f, 0.154907227f, 0.198852539f, 0.252929688f,
   0.330810547f,
};

/* the same tables as 2 byte planes (low, high byte of each half), for NEON table lookups (TBL on a 64-entry table costs
 * ~3x a 16-entry one on the A73, so 2 planes + a widening convert beat 4 float planes); test_kvq self checks them */
static const uint8_t kvq_pl6[2][64] = {
   {
      0x0c, 0x2a, 0x96, 0x24, 0xc5, 0x73, 0x29, 0xce, 0x54, 0xe2, 0x77, 0x12, 0xb2, 0x55, 0xfd, 0xa7, 0x54, 0x04,
      0x6a, 0xd1, 0x3b, 0xa7, 0x17, 0x88, 0xf6, 0xe0, 0xcc, 0xbb, 0x58, 0x3c, 0x46, 0x2e, 0x2e, 0x46, 0x3c, 0x58,
      0xbb, 0xcc, 0xe0, 0xf6, 0x88, 0x17, 0xa7, 0x3b, 0xd1, 0x6a, 0x04, 0x54, 0xa7, 0xfd, 0x55, 0xb2, 0x12, 0x77,
      0xe2, 0x54, 0xce, 0x29, 0x73, 0xc5, 0x24, 0x96, 0x2a, 0x0c
   },
   {
      0xb7, 0xb6, 0xb5, 0xb5, 0xb4, 0xb4, 0xb4, 0xb3, 0xb3, 0xb2, 0xb2, 0xb2, 0xb1, 0xb1, 0xb0, 0xb0, 0xb0, 0xb0,
      0xaf, 0xae, 0xae, 0xad, 0xad, 0xac, 0xab, 0xaa, 0xa9, 0xa8, 0xa7, 0xa5, 0xa2, 0x9c, 0x1c, 0x22, 0x25, 0x27,
      0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2d, 0x2e, 0x2e, 0x2f, 0x30, 0x30, 0x30, 0x30, 0x31, 0x31, 0x32, 0x32,
      0x32, 0x33, 0x33, 0x34, 0x34, 0x34, 0x35, 0x35, 0x36, 0x37
   },
};
static const uint8_t kvq_pl4[2][16] = {
   {
      0x4b, 0x0c, 0x5d, 0xf5, 0x74, 0x33, 0x27, 0x12, 0x12, 0x27, 0x33, 0x74, 0xf5, 0x5d, 0x0c, 0x4b
   },
   {
      0xb5, 0xb4, 0xb2, 0xb0, 0xaf, 0xad, 0xaa, 0xa4, 0x24, 0x2a, 0x2d, 0x2f, 0x30, 0x32, 0x34, 0x35
   },
};

/* the midpoints between neighbouring centroids (cb[k] + cb[k+1]) / 2: exact floats (two halves' sum fits a float's
 * significand), so the encoder's double comparisons are the simulation's; test_kvq self checks them */
static const float kvq_mid6[63] = {
   -0.412841797f, -0.3671875f, -0.335205078f, -0.309692383f, -0.288085938f, -0.269042969f, -0.251953125f,
   -0.236450195f, -0.222045898f, -0.208557129f, -0.195861816f, -0.183837891f, -0.172302246f, -0.161254883f,
   -0.150634766f, -0.140319824f, -0.130371094f, -0.120666504f, -0.111175537f, -0.101928711f, -0.0928344727f,
   -0.0839233398f, -0.0751647949f, -0.0664978027f, -0.0579528809f, -0.0494995117f, -0.0411224365f, -0.0328216553f,
   -0.0245666504f, -0.0163497925f, -0.00816726685f, 0.0f, 0.00816726685f, 0.0163497925f, 0.0245666504f, 0.0328216553f,
   0.0411224365f, 0.0494995117f, 0.0579528809f, 0.0664978027f, 0.0751647949f, 0.0839233398f, 0.0928344727f,
   0.101928711f, 0.111175537f, 0.120666504f, 0.130371094f, 0.140319824f, 0.150634766f, 0.161254883f, 0.172302246f,
   0.183837891f, 0.195861816f, 0.208557129f, 0.222045898f, 0.236450195f, 0.251953125f, 0.269042969f, 0.288085938f,
   0.309692383f, 0.335205078f, 0.3671875f, 0.412841797f,
};
static const float kvq_mid4[15] = {
   -0.291870117f, -0.225891113f, -0.176879883f, -0.135681152f, -0.0988464355f, -0.0646514893f, -0.0319824219f, 0.0f,
   0.0319824219f, 0.0646514893f, 0.0988464355f, 0.135681152f, 0.176879883f, 0.225891113f, 0.291870117f,
};

/* sign masks: kvq_sgn4[n] flips the lanes of 4 floats whose bit is set in n (a nibble of a sign mask) */
#define KVQ_S(n) {(n) & 1 ? 0x80000000u : 0, (n) & 2 ? 0x80000000u : 0, (n) & 4 ? 0x80000000u : 0, (n) & 8 ? 0x80000000u : 0}
static const uint32_t kvq_sgn4[16][4] = {KVQ_S(0), KVQ_S(1), KVQ_S(2), KVQ_S(3), KVQ_S(4), KVQ_S(5), KVQ_S(6), KVQ_S(7),
                                         KVQ_S(8), KVQ_S(9), KVQ_S(10), KVQ_S(11), KVQ_S(12), KVQ_S(13), KVQ_S(14),
                                         KVQ_S(15)};
#undef KVQ_S

/* one (layer's) view of a k6v4 cache, for jbg_attention_c (passed as its kc with f16 = 2) */
struct jbg_kvq_layer {
   const uint8_t *kq, *vq;                   /* layer bases [KV][cap][KVQ_KROW / KVQ_VROW] */
   const uint16_t *rk, *rv;                  /* ring layer bases [KV][W][hd] (IEEE half; NULL with W = 0) */
   const int32_t *rpos;                      /* [W]: this layer's tags */
   int W, l;
};

static uint64_t
kvq_splitmix(uint64_t x)
{
   x += 0x9E3779B97F4A7C15ULL;
   x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
   x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
   return x ^ (x >> 31);
}

/* bit i set: element i's sign flips before the transform (side 0 keys, 1 values) */
EXPORT uint64_t
jbg_kvq_signs(int l, int kh, int side)
{
   return kvq_splitmix(0x6B76710000000000ULL ^ ((uint64_t)l << 20) ^ ((uint64_t)kh << 4) ^ (uint64_t)side);
}

/* in registers, unnormalized: v <- H v (Sylvester order, H[i][j] = (-1)^popcount(i & j)), v = 16 x 4 floats. Every
 * output is the same correctly rounded a + b / a - b as a scalar butterfly network: strides 1 and 2 inside each vector
 * (fma(x, +-1, y) = y +- x in one rounding), strides 4 .. 32 between vectors */
static inline void
kvq_fwht64v(float32x4_t *v)
{
   const float32x4_t s1 = {1.0f, -1.0f, 1.0f, -1.0f}, s2 = {1.0f, 1.0f, -1.0f, -1.0f};
   for (int i = 0; i < 16; i++) {
      v[i] = vfmaq_f32(vrev64q_f32(v[i]), v[i], s1);          /* [a+b, a-b, c+d, c-d] */
      v[i] = vfmaq_f32(vextq_f32(v[i], v[i], 2), v[i], s2);   /* [a+c, b+d, a-c, b-d] */
   }
   for (int h = 1; h < 16; h <<= 1)
      for (int i = 0; i < 16; i += 2 * h)
         for (int j = i; j < i + h; j++) {
            float32x4_t a = v[j], b = v[j + h];
            v[j] = vaddq_f32(a, b);
            v[j + h] = vsubq_f32(a, b);
         }
}

/* the signs of sign mask sg on 4 lanes (elements 4i .. 4i+3) */
static inline float32x4_t
kvq_flip(float32x4_t x, uint64_t sg, int i)
{
   return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), vld1q_u32(kvq_sgn4[(sg >> (4 * i)) & 15])));
}

/* y = H (s o x) / 8 */
static inline void
kvq_rotate(const float *x, uint64_t sg, float *y)
{
   float32x4_t v[16];
   for (int i = 0; i < 16; i++)
      v[i] = kvq_flip(vld1q_f32(x + 4 * i), sg, i);
   kvq_fwht64v(v);
   for (int i = 0; i < 16; i++)
      vst1q_f32(y + 4 * i, vmulq_n_f32(v[i], 0.125f));
}

/* x = s o (H y) / 8, y as 16 vectors (consumed) */
static inline void
kvq_unrotate_v(float32x4_t *v, uint64_t sg, float *x)
{
   kvq_fwht64v(v);
   for (int i = 0; i < 16; i++)
      vst1q_f32(x + 4 * i, kvq_flip(vmulq_n_f32(v[i], 0.125f), sg, i));
}

/* x = s o (H y) / 8 (in place) */
static inline void
kvq_unrotate(float *y, uint64_t sg)
{
   float32x4_t v[16];
   for (int i = 0; i < 16; i++)
      v[i] = vld1q_f32(y + 4 * i);
   kvq_unrotate_v(v, sg, y);
}

static inline float
kvq_h2f(const uint8_t *p)
{
   __fp16 h;
   memcpy(&h, p, 2);
   return (float)h;
}

/* nearest centroid = how many midpoints lie strictly below u (numpy searchsorted(mid, u), side left), compared in
 * double like the simulation. Via buckets of width 1/256 over [-1, 1] (u = a coordinate of a unit vector): a bucket
 * holds at most one midpoint (they are >= 0.0082 apart), so the count = kvq_bk[bucket] (midpoints below its lower edge)
 * + (the next midpoint < u). One load and one compare instead of a 6-step search (test_kvq self checks it against
 * the search on every midpoint and bucket edge +- 1 ulp) */
#define KVQ_NB 512
static uint8_t kvq_bk6[KVQ_NB], kvq_bk4[KVQ_NB];
static float kvq_mx6[64], kvq_mx4[16];                  /* the midpoints + a sentinel (+inf) */

__attribute__((constructor)) static void
kvq_tables_init(void)
{
   for (int k = 0; k < 64; k++)
      kvq_mx6[k] = k < 63 ? kvq_mid6[k] : INFINITY;
   for (int k = 0; k < 16; k++)
      kvq_mx4[k] = k < 15 ? kvq_mid4[k] : INFINITY;
   for (int j = 0; j < KVQ_NB; j++) {
      double e = -1.0 + (double)j / 256;                 /* the bucket's lower edge (exact) */
      int c6 = 0, c4 = 0;
      while (c6 < 63 && (double)kvq_mid6[c6] < e)
         c6++;
      while (c4 < 15 && (double)kvq_mid4[c4] < e)
         c4++;
      kvq_bk6[j] = (uint8_t)c6;
      kvq_bk4[j] = (uint8_t)c4;
   }
}

static inline int
kvq_bucket(double u)
{
   double f = floor((u + 1.0) * 256);
   return f >= 0 ? (f < KVQ_NB ? (int)f : KVQ_NB - 1) : 0;   /* also NaN -> 0 */
}

static inline int
kvq_code6(double u)
{
   int c = kvq_bk6[kvq_bucket(u)];
   return c + ((double)kvq_mx6[c] < u);
}

static inline int
kvq_code4(double u)
{
   int c = kvq_bk4[kvq_bucket(u)];
   return c + ((double)kvq_mx4[c] < u);
}

/* one vector x [64] (original basis) -> its row (side 0: key, 50 bytes; 1: value, 34 bytes) */
EXPORT void
jbg_kvq_encode(const float *x, uint64_t sg, int side, uint8_t *row)
{
   float y[64];
   int c[64];
   kvq_rotate(x, sg, y);
   double ss = 0;
   for (int i = 0; i < 64; i++)
      ss += (double)y[i] * y[i];
   const float *cb = side ? kvq_cb4 : kvq_cb6;
   double n = sqrt(ss), inv = n > 0 ? 1.0 / n : 0, un = 0;
   for (int i = 0; i < 64; i++)
      c[i] = side ? kvq_code4(y[i] * inv) : kvq_code6(y[i] * inv);
   for (int i = 0; i < 64; i++)
      un += (double)cb[c[i]] * cb[c[i]];
   __fp16 sc = (__fp16)(un > 0 ? n / sqrt(un) : 0.0);
   if (side) {
      for (int j = 0; j < 32; j++)
         row[j] = (uint8_t)(c[j] | c[32 + j] << 4);
      memcpy(row + 32, &sc, 2);
   } else {
      for (int j = 0; j < 16; j++) {
         int a = c[j], b = c[16 + j], d = c[32 + j], e = c[48 + j];
         row[3 * j] = (uint8_t)(a | b << 6);
         row[3 * j + 1] = (uint8_t)(b >> 2 | d << 4);
         row[3 * j + 2] = (uint8_t)(d >> 4 | e << 2);
      }
      memcpy(row + 48, &sc, 2);
   }
}

/* the low / high byte planes of 16 halves -> the 16 floats, in order */
static inline void
kvq_zip2(uint8x16_t lo, uint8x16_t hi, float32x4_t *f)
{
   float16x8_t a = vreinterpretq_f16_u8(vzip1q_u8(lo, hi)), b = vreinterpretq_f16_u8(vzip2q_u8(lo, hi));
   f[0] = vcvt_f32_f16(vget_low_f16(a));
   f[1] = vcvt_high_f32_f16(a);
   f[2] = vcvt_f32_f16(vget_low_f16(b));
   f[3] = vcvt_high_f32_f16(b);
}

/* a key row's 6-bit codes as 4 x 16 bytes, in element order */
static inline void
kvq_unpack6v(const uint8_t *row, uint8x16_t *idx)
{
   uint8x16x3_t v = vld3q_u8(row);
   idx[0] = vandq_u8(v.val[0], vdupq_n_u8(63));
   idx[1] = vorrq_u8(vshrq_n_u8(v.val[0], 6), vshlq_n_u8(vandq_u8(v.val[1], vdupq_n_u8(15)), 2));
   idx[2] = vorrq_u8(vshrq_n_u8(v.val[1], 4), vshlq_n_u8(vandq_u8(v.val[2], vdupq_n_u8(3)), 4));
   idx[3] = vshrq_n_u8(v.val[2], 2);
}

/* a row's codes -> centroids in the rotated basis, times its scale, as 16 vectors */
static inline void
kvq_centroids_v(const uint8_t *row, int side, float32x4_t *y)
{
   uint8x16_t idx[4];
   float s;
   if (side) {
      uint8x16_t lo = vld1q_u8(row), hi = vld1q_u8(row + 16);
      idx[0] = vandq_u8(lo, vdupq_n_u8(15));
      idx[1] = vandq_u8(hi, vdupq_n_u8(15));
      idx[2] = vshrq_n_u8(lo, 4);
      idx[3] = vshrq_n_u8(hi, 4);
      uint8x16_t P0 = vld1q_u8(kvq_pl4[0]), P1 = vld1q_u8(kvq_pl4[1]);
      for (int k = 0; k < 4; k++)
         kvq_zip2(vqtbl1q_u8(P0, idx[k]), vqtbl1q_u8(P1, idx[k]), y + 4 * k);
      s = kvq_h2f(row + 32);
   } else {
      kvq_unpack6v(row, idx);
      uint8x16x4_t P0 = vld1q_u8_x4(kvq_pl6[0]), P1 = vld1q_u8_x4(kvq_pl6[1]);
      for (int k = 0; k < 4; k++)
         kvq_zip2(vqtbl4q_u8(P0, idx[k]), vqtbl4q_u8(P1, idx[k]), y + 4 * k);
      s = kvq_h2f(row + 48);
   }
   for (int i = 0; i < 16; i++)
      y[i] = vmulq_n_f32(y[i], s);
}

/* row -> the vector in the original basis [64] */
EXPORT void
jbg_kvq_decode(const uint8_t *row, uint64_t sg, int side, float *x)
{
   float32x4_t v[16];
   kvq_centroids_v(row, side, v);
   kvq_unrotate_v(v, sg, x);
}

/* rows src [n, KV, hd] (positions pos0 .. pos0+n-1, original basis) into layer l of a k6v4 cache, one side:
 * qbase = the layer's row base [KV][cap][row], rbase = its ring base [KV][W][hd] (NULL / W = 0: no ring), rpos its
 * tags [W]. The first nreal rows are real; the last min(nreal, W) of them also go to the ring; every other row of the
 * range drops its ring entry if it had one (its content changed). Rows apart: the same bits whatever the thread
 * count. */
EXPORT void
jbg_kvq_store(uint8_t *qbase, uint16_t *rbase, int32_t *rpos, int W, const float *src, int pos0, int n, int nreal,
              int KV, int hd, int cap, int l, int side)
{
   const size_t rb = side ? KVQ_VROW : KVQ_KROW;
   if (nreal > n)
      nreal = n;
   int r0 = W > 0 ? (nreal > W ? nreal - W : 0) : nreal;   /* rows r0 .. nreal-1 go to the ring */
#pragma omp parallel for schedule(static) collapse(2) if (n * KV > 8)   /* a decode step: its KV heads */
   for (int t = 0; t < n; t++)
      for (int h = 0; h < KV; h++) {
         const float *s = src + ((size_t)t * KV + h) * hd;
         jbg_kvq_encode(s, jbg_kvq_signs(l, h, side), side, qbase + ((size_t)h * cap + pos0 + t) * rb);
         if (rbase && t >= r0 && t < nreal) {
            uint16_t *d = rbase + ((size_t)h * W + (pos0 + t) % W) * hd;
            for (int i = 0; i < hd; i += 4)
               vst1_u16(d + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(s + i))));
         }
      }
   if (W > 0)
      for (int t = 0; t < n; t++) {
         int p = pos0 + t;
         if (t >= r0 && t < nreal)
            rpos[p % W] = p;
         else if (rpos[p % W] == p)
            rpos[p % W] = -1;
      }
}

/* position s of KV head kh, one side, as floats in the original basis (ring if it holds s, else the codes) */
EXPORT void
jbg_kvq_row(const struct jbg_kvq_layer *ql, int cap, int kh, int s, int side, int hd, float *dst)
{
   if (ql->W > 0 && ql->rpos[s % ql->W] == s) {
      const uint16_t *r = (side ? ql->rv : ql->rk) + ((size_t)kh * ql->W + s % ql->W) * hd;
      for (int i = 0; i < hd; i += 4)
         vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + i))));
      return;
   }
   const uint8_t *row = (side ? ql->vq : ql->kq) + ((size_t)kh * cap + s) * (side ? KVQ_VROW : KVQ_KROW);
   jbg_kvq_decode(row, jbg_kvq_signs(ql->l, kh, side), side, dst);
}

/* a key row's 64 6-bit codes -> 64 bytes, in element order */
static inline void
kvq_unpack6(const uint8_t *row, uint8_t *ix)
{
   uint8x16_t idx[4];
   kvq_unpack6v(row, idx);
   for (int k = 0; k < 4; k++)
      vst1q_u8(ix + 16 * k, idx[k]);
}

/* scores of positions a .. b-1 from their key codes: sc[t] = (qs . c(codes)) x scale_t, qs = the rotated, 1/8-scaled
 * q. 8 rows at a time with one accumulator each (one row alone is a single dependent chain: the A73 then idles) */
static inline void
kvq_scores_codes(const float *qs, const uint8_t *kb, int a, int b, float *sc, float *mx)
{
   uint8x16x4_t P0 = vld1q_u8_x4(kvq_pl6[0]), P1 = vld1q_u8_x4(kvq_pl6[1]);
   float32x4_t m4 = vdupq_n_f32(*mx);
   int t = a;
   for (; t + 8 <= b; t += 8) {
      uint8_t ix[8][64] __attribute__((aligned(16)));
      uint16_t hs[8];
      for (int r = 0; r < 8; r++) {
         const uint8_t *row = kb + (size_t)(t + r) * KVQ_KROW;
         kvq_unpack6(row, ix[r]);
         memcpy(&hs[r], row + 48, 2);
      }
      float32x4_t acc[8];
      for (int r = 0; r < 8; r++)
         acc[r] = vdupq_n_f32(0);
      for (int k = 0; k < 4; k++) {
         float32x4_t q0 = vld1q_f32(qs + 16 * k), q1 = vld1q_f32(qs + 16 * k + 4);
         float32x4_t q2 = vld1q_f32(qs + 16 * k + 8), q3 = vld1q_f32(qs + 16 * k + 12);
         for (int r = 0; r < 8; r++) {
            uint8x16_t idx = vld1q_u8(ix[r] + 16 * k);
            float32x4_t f[4];
            kvq_zip2(vqtbl4q_u8(P0, idx), vqtbl4q_u8(P1, idx), f);
            acc[r] = vfmaq_f32(acc[r], q0, f[0]);
            acc[r] = vfmaq_f32(acc[r], q1, f[1]);
            acc[r] = vfmaq_f32(acc[r], q2, f[2]);
            acc[r] = vfmaq_f32(acc[r], q3, f[3]);
         }
      }
      float32x4_t s0 = vpaddq_f32(vpaddq_f32(acc[0], acc[1]), vpaddq_f32(acc[2], acc[3]));
      float32x4_t s1 = vpaddq_f32(vpaddq_f32(acc[4], acc[5]), vpaddq_f32(acc[6], acc[7]));
      float16x8_t hf = vreinterpretq_f16_u16(vld1q_u16(hs));
      s0 = vmulq_f32(s0, vcvt_f32_f16(vget_low_f16(hf)));
      s1 = vmulq_f32(s1, vcvt_high_f32_f16(hf));
      vst1q_f32(sc + t, s0);
      vst1q_f32(sc + t + 4, s1);
      m4 = vmaxq_f32(m4, vmaxq_f32(s0, s1));
   }
   float m = vmaxvq_f32(m4);
   for (; t < b; t++) {                                 /* the last < 8 rows one by one */
      const uint8_t *row = kb + (size_t)t * KVQ_KROW;
      uint8_t ix[64] __attribute__((aligned(16)));
      kvq_unpack6(row, ix);
      float32x4_t acc = vdupq_n_f32(0);
      for (int k = 0; k < 4; k++) {
         uint8x16_t idx = vld1q_u8(ix + 16 * k);
         float32x4_t f[4];
         kvq_zip2(vqtbl4q_u8(P0, idx), vqtbl4q_u8(P1, idx), f);
         for (int j = 0; j < 4; j++)
            acc = vfmaq_f32(acc, vld1q_f32(qs + 16 * k + 4 * j), f[j]);
      }
      float d = vaddvq_f32(acc) * kvq_h2f(row + 48);
      sc[t] = d;
      m = d > m ? d : m;
   }
   *mx = m;
}

/* ar[16] (rotated basis) += sum over positions a .. b-1 of p_t x scale_t x c(value codes) */
static inline void
kvq_values_codes(const uint8_t *vb, int a, int b, const float *p, float32x4_t *ar)
{
   uint8x16_t P0 = vld1q_u8(kvq_pl4[0]), P1 = vld1q_u8(kvq_pl4[1]);
   for (int t = a; t < b; t++) {
      const uint8_t *row = vb + (size_t)t * KVQ_VROW;
      float w = p[t] * kvq_h2f(row + 32);
      uint8x16_t lo = vld1q_u8(row), hi = vld1q_u8(row + 16);
      uint8x16_t idx[4] = {vandq_u8(lo, vdupq_n_u8(15)), vandq_u8(hi, vdupq_n_u8(15)), vshrq_n_u8(lo, 4),
                           vshrq_n_u8(hi, 4)};
      for (int k = 0; k < 4; k++) {
         float32x4_t f[4];
         kvq_zip2(vqtbl1q_u8(P0, idx[k]), vqtbl1q_u8(P1, idx[k]), f);
         for (int j = 0; j < 4; j++)
            ar[4 * k + j] = vfmaq_n_f32(ar[4 * k + j], f[j], w);
      }
   }
}

/* one head of decode attention over positions 0 .. S-1 (see the header). runs [nrun][2]: the code positions as
 * [a, b) ranges; ring [nring]: the positions the window holds, both ascending. sc: scratch [S + 4] */
static void
kvq_attn_head(const float *qh, const struct jbg_kvq_layer *ql, int cap, int kh, int S, float scale, const int *runs,
              int nrun, const int *ring, int nring, float *sc, float *o)
{
   const int W = ql->W;
   const uint64_t sk = jbg_kvq_signs(ql->l, kh, 0), sv = jbg_kvq_signs(ql->l, kh, 1);
   float qs[64], y[64];
   kvq_rotate(qh, sk, qs);
   for (int i = 0; i < 64; i++)
      qs[i] *= scale;
   const uint8_t *kb = ql->kq + (size_t)kh * cap * KVQ_KROW, *vb = ql->vq + (size_t)kh * cap * KVQ_VROW;
   const uint16_t *rkb = W ? ql->rk + (size_t)kh * W * 64 : NULL, *rvb = W ? ql->rv + (size_t)kh * W * 64 : NULL;
   float mx = -INFINITY;
   for (int r = 0; r < nrun; r++)
      kvq_scores_codes(qs, kb, runs[2 * r], runs[2 * r + 1], sc, &mx);
   for (int j = 0; j < nring; j++) {                    /* window rows: as jbg_attn_decode_hm on the half cache */
      int t = ring[j];
      const uint16_t *r = rkb + (size_t)(t % W) * 64;
      float32x4_t a = vdupq_n_f32(0), b = a;
      for (int i = 0; i < 64; i += 8) {
         a = vfmaq_f32(a, vld1q_f32(qh + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + i))));
         b = vfmaq_f32(b, vld1q_f32(qh + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + i + 4))));
      }
      float d = vaddvq_f32(vaddq_f32(a, b)) * scale;
      sc[t] = d;
      mx = d > mx ? d : mx;
   }
   for (int t = S; t < ((S + 3) & ~3); t++)
      sc[t] = -INFINITY;
   float32x4_t m4 = vdupq_n_f32(mx), sum4 = vdupq_n_f32(0);
   for (int t = 0; t < S; t += 4) {
      float32x4_t e = exp_neg_f32(vsubq_f32(vld1q_f32(sc + t), m4));
      vst1q_f32(sc + t, e);
      sum4 = vaddq_f32(sum4, e);
   }
   float inv = 1.0f / vaddvq_f32(sum4);
   float32x4_t ao[16], ar[16];                          /* original-basis (ring) and rotated-basis sums */
   for (int i = 0; i < 16; i++)
      ao[i] = ar[i] = vdupq_n_f32(0);
   for (int r = 0; r < nrun; r++)
      kvq_values_codes(vb, runs[2 * r], runs[2 * r + 1], sc, ar);
   for (int j = 0; j < nring; j++) {
      int t = ring[j];
      float p = sc[t];
      const uint16_t *r = rvb + (size_t)(t % W) * 64;
      for (int i = 0; i < 16; i++)
         ao[i] = vfmaq_n_f32(ao[i], vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + 4 * i))), p);
   }
   for (int i = 0; i < 16; i++)
      vst1q_f32(y + 4 * i, ar[i]);
   kvq_unrotate(y, sv);
   for (int i = 0; i < 16; i++)
      vst1q_f32(o + 4 * i, vmulq_n_f32(vaddq_f32(ao[i], vld1q_f32(y + 4 * i)), inv));
}

/* jbg_attn_decode_hm on a k6v4 cache layer: q [H, 64] -> out [H, 64], keys / values 0 .. S-1 */
EXPORT void
jbg_kvq_attn_decode(const float *q, const struct jbg_kvq_layer *ql, float *out, int S, int H, int KV, int cap)
{
   const int g = H / KV, W = ql->W;
   const float scale = 1.0f / 8.0f;                    /* 1 / sqrt(64) */
   /* which positions the window answers for (rpos[t % W] == t), once for all heads: the rest as [a, b) runs */
   int nring = 0, nrun = 0;
   int *ring = malloc(((size_t)(W < S ? W : S) + 1) * sizeof(int)), *runs = malloc(((size_t)W + 2) * 2 * sizeof(int));
   uint8_t *inr = W ? calloc((size_t)S, 1) : NULL;
   for (int j = 0; j < W; j++) {
      int p = ql->rpos[j];
      if (p >= 0 && p < S && p % W == j)
         inr[p] = 1;
   }
   for (int t = 0; t < S;) {
      if (inr && inr[t]) {
         ring[nring++] = t++;
         continue;
      }
      int a = t;
      while (t < S && !(inr && inr[t]))
         t++;
      runs[2 * nrun] = a;
      runs[2 * nrun + 1] = t;
      nrun++;
   }
#pragma omp parallel
   {
      float *sc = malloc(((size_t)S + 4) * sizeof(float));
#pragma omp for schedule(dynamic)
      for (int h = 0; h < H; h++)
         kvq_attn_head(q + (size_t)h * 64, ql, cap, h / g, S, scale, runs, nrun, ring, nring, sc, out + (size_t)h * 64);
      free(sc);
   }
   free(inr);
   free(ring);
   free(runs);
}
