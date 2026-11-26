#pragma once

#ifdef __X86SIM__
  #define AIE_BLOCK_QUAL static thread_local const
  #define AIE_PTR_TBL_QUAL static thread_local
#else
  #define AIE_BLOCK_QUAL alignas(aie::vector_decl_align) const
  #define AIE_PTR_TBL_QUAL
#endif


AIE_BLOCK_QUAL int32_t bias_output_projection_aie_0[64] = {-12, 52, 18, -23, -30, 40, 7, -8, 17, -15, -28, -7, -37, 11, -31, 0, -29, -7, -26, -14, -12, 17, 7, -22, -5, 42, -26, -8, -10, -17, 27, -40, 2, -32, 29, -10, 13, 10, 27, -13, 6, 9, -11, -2, 12, 26, -21, -22, 4, -8, 28, 12, 34, 19, 36, -17, -20, 11, -19, -71, -4, -1, 11, 1};


AIE_BLOCK_QUAL int32_t bias_output_projection_aie_1[64] = {-17, -1, -13, 16, -8, -7, 16, -2, 10, 24, 0, 18, 4, 15, 10, 17, -33, 4, 7, -5, 23, -13, 3, 18, 7, 34, -1, 7, 52, 0, -36, -22, 9, 47, 5, 13, 2, 3, -17, 6, -49, -31, 5, -8, -15, 11, 5, -13, -2, -20, -20, 5, 7, 17, -4, 10, -38, -20, -5, -16, 31, 1, 2, -37};


AIE_BLOCK_QUAL int32_t bias_output_projection_aie_2[64] = {-3, 5, -25, 3, -9, -28, 4, 17, -7, 12, 29, -14, -35, 4, -24, -2, 27, -18, 8, 26, 24, -20, 28, 4, 16, 7, -6, -12, -26, 14, 15, -8, 15, -45, -7, 17, 33, 31, 26, 31, 13, -7, -13, 10, 2, -11, 2, -1, 16, 3, -16, -1, -23, -17, -31, -11, 12, 13, 31, -4, 1, -11, -31, -45};


AIE_PTR_TBL_QUAL int32_t const* bias_output_projection_aie[3] = {
  bias_output_projection_aie_0, 
  bias_output_projection_aie_1, 
  bias_output_projection_aie_2
};

#undef AIE_BLOCK_QUAL
#undef AIE_PTR_TBL_QUAL