#pragma once

#ifdef __X86SIM__
  #define AIE_BLOCK_QUAL static thread_local const
  #define AIE_PTR_TBL_QUAL static thread_local
#else
  #define AIE_BLOCK_QUAL alignas(aie::vector_decl_align) const
  #define AIE_PTR_TBL_QUAL
#endif


AIE_BLOCK_QUAL int32_t bias_mlp_fc2_aie_0[48] = {1, -10, -26, -5, -14, 4, -18, -19, 10, -17, -16, 16, -22, 33, 33, -30, -4, 5, 15, -12, 38, -8, -24, -13, 31, 26, 2, -8, -19, 17, -8, -4, -6, 29, 4, 39, 14, -4, -5, -28, 28, 7, -1, 23, 23, -6, 30, -15};


AIE_BLOCK_QUAL int32_t bias_mlp_fc2_aie_1[48] = {-19, -34, -11, 13, 43, 8, 44, 22, -27, 18, 32, -55, 5, 53, -18, -24, -7, 14, -4, -7, 3, -31, 7, 9, -15, 11, -28, 5, 12, 9, 2, 18, 11, -7, -24, -12, -17, 20, -9, -2, -12, 21, 43, -4, -20, 9, -19, 11};


AIE_BLOCK_QUAL int32_t bias_mlp_fc2_aie_2[48] = {10, -8, -12, -2, -15, -22, -22, 22, -37, 0, -10, -3, -24, -18, -10, 19, 9, 29, 14, -27, -2, 14, -17, 1, 26, -41, -4, -11, 1, 9, 15, 9, -13, 27, 9, -26, 21, -24, 33, 43, -33, 7, 7, -10, -6, 20, 25, -38};


AIE_BLOCK_QUAL int32_t bias_mlp_fc2_aie_3[48] = {-22, 20, -3, -22, -26, -22, 3, 0, -14, -26, -2, -20, -14, 11, -2, -2, 24, 1, -11, 33, 53, -2, 0, 1, 50, 21, -15, -16, 2, 23, 13, 33, -18, 0, 6, 7, -17, -34, -27, 15, 14, -19, -24, 30, 13, 18, 20, -52};


AIE_PTR_TBL_QUAL int32_t const* bias_mlp_fc2_aie[4] = {
  bias_mlp_fc2_aie_0, 
  bias_mlp_fc2_aie_1, 
  bias_mlp_fc2_aie_2, 
  bias_mlp_fc2_aie_3
};

#undef AIE_BLOCK_QUAL
#undef AIE_PTR_TBL_QUAL