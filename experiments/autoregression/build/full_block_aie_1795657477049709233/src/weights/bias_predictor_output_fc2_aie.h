#pragma once

#ifdef __X86SIM__
  #define AIE_BLOCK_QUAL static thread_local const
  #define AIE_PTR_TBL_QUAL static thread_local
#else
  #define AIE_BLOCK_QUAL alignas(aie::vector_decl_align) const
  #define AIE_PTR_TBL_QUAL
#endif


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_0[32] = {401, -14, -600, 486, 68, 457, -409, -237, 155, 191, -451, -223, -51, -510, 235, -264, 212, -35, -376, -73, 224, -81, 357, 421, -166, 415, -367, -181, 137, 55, 149, -249};


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_1[32] = {254, -118, -30, 72, 172, 158, 353, -171, 336, -574, 389, -236, 44, -204, -162, -383, -419, 351, -405, 0, 130, 20, 313, -622, -148, 267, -109, -4, -74, 135, 211, -286};


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_2[32] = {-166, 314, -151, -520, 112, 79, -146, 828, 314, 474, -157, -139, -194, -194, -11, -720, 236, 88, -196, -256, -386, -173, 284, -780, 52, -284, -139, 332, -134, -86, 412, 179};


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_3[32] = {351, -221, -1, -81, 82, 364, 327, -201, 238, 28, 47, 705, 299, -242, 214, -300, -214, 4, 189, 585, -115, 470, -467, 793, -198, 358, -11, 78, 528, -204, -198, -14};


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_4[32] = {-188, -142, 447, 87, -428, 508, -98, -294, 454, 58, -671, 649, 669, 240, -179, 204, -355, -169, 143, -87, -363, 3, 346, -110, 26, 563, 601, -15, 367, 126, -278, 250};


AIE_BLOCK_QUAL int32_t bias_predictor_output_fc2_aie_5[32] = {52, -565, -473, -84, 349, 39, 152, -197, -188, 99, -300, 215, 231, -143, -244, 721, 332, -19, -76, 111, -412, -360, 520, -734, 323, 600, 163, -106, -585, -167, 357, 322};


AIE_PTR_TBL_QUAL int32_t const* bias_predictor_output_fc2_aie[6] = {
  bias_predictor_output_fc2_aie_0, 
  bias_predictor_output_fc2_aie_1, 
  bias_predictor_output_fc2_aie_2, 
  bias_predictor_output_fc2_aie_3, 
  bias_predictor_output_fc2_aie_4, 
  bias_predictor_output_fc2_aie_5
};

#undef AIE_BLOCK_QUAL
#undef AIE_PTR_TBL_QUAL