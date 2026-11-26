#pragma once

#ifdef __X86SIM__
  #define AIE_BLOCK_QUAL static thread_local const
  #define AIE_PTR_TBL_QUAL static thread_local
#else
  #define AIE_BLOCK_QUAL alignas(aie::vector_decl_align) const
  #define AIE_PTR_TBL_QUAL
#endif


AIE_BLOCK_QUAL int32_t bias_transform_aie_0[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_BLOCK_QUAL int32_t bias_transform_aie_1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_BLOCK_QUAL int32_t bias_transform_aie_2[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_BLOCK_QUAL int32_t bias_transform_aie_3[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_BLOCK_QUAL int32_t bias_transform_aie_4[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_BLOCK_QUAL int32_t bias_transform_aie_5[32] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};


AIE_PTR_TBL_QUAL int32_t const* bias_transform_aie[6] = {
  bias_transform_aie_0, 
  bias_transform_aie_1, 
  bias_transform_aie_2, 
  bias_transform_aie_3, 
  bias_transform_aie_4, 
  bias_transform_aie_5
};

#undef AIE_BLOCK_QUAL
#undef AIE_PTR_TBL_QUAL