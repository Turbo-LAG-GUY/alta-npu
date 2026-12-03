/* gemm_kernels.h: NIR builder for the strided FP32 matrix multiply of gemm_desc.h on the NPU shader core (etnaviv
 * compute port, ~/Documents/AI_Projects/mesa-compute). Same NIR forms as the proven harness kernels in
 * npu-shader/cs_kernels.h: MESA_SHADER_KERNEL, 32-bit load_kernel_input / load_global / store_global,
 * global invocation IDs of a 2D grid (as t4x4/tgather), loops as in loopsum (step 6e), ffma as in fma.
 *
 * Thread (x, y) computes C(m = y, n = x*vn .. x*vn + vn - 1). Shapes and strides are compile-time constants (one
 * compiled kernel per use); the 7 kernel-input words are listed in gemm_desc.h. No barriers and no shared memory, so
 * the barrier register limit of the core (workgroups with barriers above 512 vec4 registers hang it) does not apply.
 */
#ifndef GEMM_KERNELS_H
#define GEMM_KERNELS_H

#include "compiler/nir/nir_builder.h"
#include "gemm_desc.h"

static nir_def *
gemm_arg(nir_builder *b, unsigned i)
{
   return nir_load_kernel_input(b, 1, 32, nir_imm_int(b, i * 4), .base = 0, .range = GEMM_ARGS * 4);
}

static nir_def *
gemm_ld(nir_builder *b, nir_def *addr, unsigned comps)
{
   return nir_load_global(b, comps, 32, addr, .align_mul = comps == 4 ? 16 : 4);
}

/* count terms starting at a_addr / b_addr (byte offsets of term t are immediates), accumulated into acc */
static nir_def *
gemm_terms(nir_builder *b, const struct gemm_desc *d, nir_def *acc, nir_def *a_addr, nir_def *b_addr,
           unsigned count)
{
   for (unsigned t = 0; t < count; t++) {
      nir_def *bv;
      if (gemm_b_vec4(d))
         bv = gemm_ld(b, nir_iadd_imm(b, b_addr, t * d->b_ks * 4), 4);
      else if (d->vn == 4) {
         nir_def *c[4];
         for (unsigned j = 0; j < 4; j++)
            c[j] = gemm_ld(b, nir_iadd_imm(b, b_addr, (t * d->b_ks + j * d->b_ns) * 4), 1);
         bv = nir_vec(b, c, 4);
      } else
         bv = gemm_ld(b, nir_iadd_imm(b, b_addr, t * d->b_ks * 4), 1);

      if (d->flags & G_A_ONES) {
         acc = nir_fadd(b, acc, bv);
      } else {
         nir_def *a = gemm_ld(b, nir_iadd_imm(b, a_addr, t * d->a_ks * 4), 1);
         acc = nir_ffma(b, d->vn == 4 ? nir_replicate(b, a, 4) : a, bv, acc);
      }
   }
   return acc;
}

static nir_shader *
gemm_build(const nir_shader_compiler_options *opts, const struct gemm_desc *d)
{
   nir_builder bld = nir_builder_init_simple_shader(MESA_SHADER_KERNEL, opts, "gemm_%s", d->name);
   nir_builder *b = &bld;
   b->shader->info.workgroup_size_variable = true;
   const unsigned vn = d->vn;

   nir_def *gid = nir_load_global_invocation_id(b, 32);
   nir_def *m = nir_channel(b, gid, 1);
   nir_def *n0 = vn == 4 ? nir_ishl_imm(b, nir_channel(b, gid, 0), 2) : nir_channel(b, gid, 0);

   nir_def *c_base = gemm_arg(b, GEMM_ARG_C), *a_base = gemm_arg(b, GEMM_ARG_A), *b_base = gemm_arg(b, GEMM_ARG_B);
   nir_def *a_row = nir_iadd(b, a_base, nir_imul_imm(b, m, d->a_ms * 4));
   nir_def *b_col = nir_iadd(b, b_base, nir_imul_imm(b, n0, d->b_ns * 4));
   nir_def *zero = nir_imm_zero(b, vn, 32);

   nir_def *acc;
   if (d->K <= GEMM_STRAIGHT_K) {
      acc = gemm_terms(b, d, zero, a_row, b_col, d->K);
   } else {
      const struct glsl_type *acc_t = vn == 4 ? glsl_vec4_type() : glsl_float_type();
      nir_variable *acc_v = nir_local_variable_create(b->impl, acc_t, "acc");
      nir_variable *k_v = nir_local_variable_create(b->impl, glsl_uint_type(), "k");
      nir_variable *a_v = nir_local_variable_create(b->impl, glsl_uint_type(), "a_addr");
      nir_variable *b_v = nir_local_variable_create(b->impl, glsl_uint_type(), "b_addr");
      nir_store_var(b, acc_v, zero, BITFIELD_MASK(vn));
      nir_store_var(b, k_v, nir_imm_int(b, 0), 0x1);
      nir_store_var(b, a_v, a_row, 0x1);
      nir_store_var(b, b_v, b_col, 0x1);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_def *k = nir_load_var(b, k_v);
         nir_push_if(b, nir_uge_imm(b, k, d->K));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);

         nir_def *aa = nir_load_var(b, a_v), *ba = nir_load_var(b, b_v);
         nir_store_var(b, acc_v, gemm_terms(b, d, nir_load_var(b, acc_v), aa, ba, GEMM_UNROLL), BITFIELD_MASK(vn));
         nir_store_var(b, a_v, nir_iadd_imm(b, aa, GEMM_UNROLL * d->a_ks * 4), 0x1);
         nir_store_var(b, b_v, nir_iadd_imm(b, ba, GEMM_UNROLL * d->b_ks * 4), 0x1);
         nir_store_var(b, k_v, nir_iadd_imm(b, k, GEMM_UNROLL), 0x1);
      }
      nir_pop_loop(b, loop);
      acc = nir_load_var(b, acc_v);
   }

   /* epilogue, in gemm_desc.h's order */
   nir_def *cm_off = nir_iadd(b, nir_imul_imm(b, m, d->ldc * 4), nir_ishl_imm(b, n0, 2));
   nir_def *c_addr = nir_iadd(b, c_base, cm_off);
   nir_def *auxv = NULL;
   if (d->flags & (G_SUB_AUX | G_MASK_AUX))
      auxv = gemm_ld(b, nir_iadd(b, gemm_arg(b, GEMM_ARG_AUX), cm_off), vn);

   nir_def *v = acc;
   if (d->flags & G_BIAS)
      v = nir_fadd(b, v, gemm_ld(b, nir_iadd(b, gemm_arg(b, GEMM_ARG_BIAS), nir_ishl_imm(b, n0, 2)), vn));
   if (d->flags & G_SUB_AUX)
      v = nir_fsub(b, v, auxv);
   nir_def *alpha = gemm_arg(b, GEMM_ARG_ALPHA);
   v = nir_fmul(b, v, vn == 4 ? nir_replicate(b, alpha, 4) : alpha);
   if (d->flags & G_BETA) {
      nir_def *beta = gemm_arg(b, GEMM_ARG_BETA);
      v = nir_ffma(b, vn == 4 ? nir_replicate(b, beta, 4) : beta, gemm_ld(b, c_addr, vn), v);
   }
   if (d->flags & G_RELU)
      v = nir_fmax(b, v, zero);
   if (d->flags & G_MASK_AUX)
      v = nir_bcsel(b, nir_flt(b, zero, auxv), v, zero);

   nir_store_global(b, v, c_addr, .write_mask = BITFIELD_MASK(vn), .align_mul = vn == 4 ? 16 : 4);
   return b->shader;
}

#endif
