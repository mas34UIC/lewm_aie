#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <cstdint>

// Resolved per-instance configuration for each emitted AIE subgraph.
// Some values are consumed directly by generated graph code, while others are mirrored here for visibility/debugging.

struct aie4ml_buffer_location {
  int col;
  int row;
  int bank_count;
  int bank0;
  int bank1;
};

// The banks of its own tile each kernel's stack and small parameters, and its weights, take (op_impls/base.py).
constexpr int AIE4ML_STACK_BANK = 1;
constexpr int AIE4ML_WEIGHT_BANK = 2;

struct L1Cfg {
  using input_t  = int8_t;
  using output_t = int8_t;
  using acc_scalar_t = acc32;
  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int ROWS = 4;
  static constexpr int COLS = 192;
  static constexpr int VEC  = 32;
  static constexpr int GAMMA_SHIFT = 14;
  static constexpr int BETA_FRAC   = 14;
  static constexpr int SCALE_FRAC  = 14;
  static constexpr int MEAN_FRAC   = 6;
  static constexpr int OUT_SHIFT   = 4;
  static constexpr int EPS_Q0      = 1;
  static constexpr bool LAYOUT_TILED = true;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };

  static constexpr int  MICROTILE_OUTER = 4;
  static constexpr int  MICROTILE_INNER = 8;
  static constexpr bool TRANSPOSE_INPUT = false;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
  static constexpr int col_placement = 1;
  static constexpr int row_placement = 0;
};
// One configuration per logical dynamic-affine op. All dimensions, precisions,
// shifts and buffer placements come from its resolved AIE4ML implementation.
struct L2Cfg {
  using x_t = int8_t;
  using gain_t = int8_t;
  using shift_t = int8_t;
  using result_t = int8_t;
  using acc_scalar_t = acc32;

  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int VEC_SIZE = 64;
  static constexpr int TILE_ELEMENTS = 768;

  // Every input is a runtime tensor: no modulation vector is compiled in.
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location IN3_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };


  // X_q * G_q has frac(X)+frac(G) fractional bits. Shift B_q into
  // that domain before adding, then round once into the output domain.
  static constexpr int BIAS_SHIFT = 4;
  static constexpr int OUTPUT_SHIFT = 5;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif

  static constexpr int col_placement = 2;
  static constexpr int row_placement = 0;
};
struct L3Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 6; static constexpr int CAS_NUM = 7;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = false;
  static constexpr bool USE_RELU = false;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 7;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[42] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { 3, 0, 2, 0, 3 },
    { 4, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 4, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 4, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 1, 3, 2, 0, 3 },
    { 2, 3, 2, 0, 3 },
    { 3, 3, 2, 0, 3 },
    { 4, 3, 2, 0, 3 },
    { -1, 4, 2, 0, 3 },
    { 0, 4, 2, 0, 3 },
    { 1, 4, 2, 0, 3 },
    { 2, 4, 2, 0, 3 },
    { 3, 4, 2, 0, 3 },
    { 4, 4, 2, 0, 3 },
    { -1, 5, 2, 0, 3 },
    { 0, 5, 2, 0, 3 },
    { 1, 5, 2, 0, 3 },
    { 2, 5, 2, 0, 3 },
    { 3, 5, 2, 0, 3 },
    { 4, 5, 2, 0, 3 },
    { -1, 6, 2, 0, 3 },
    { 0, 6, 2, 0, 3 },
    { 1, 6, 2, 0, 3 },
    { 2, 6, 2, 0, 3 },
    { 3, 6, 2, 0, 3 },
    { 4, 6, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[7] = {
    { 5, 0, 2, 0, 3 },
    { 5, 1, 2, 0, 3 },
    { 5, 2, 2, 0, 3 },
    { 5, 3, 2, 0, 3 },
    { 5, 4, 2, 0, 3 },
    { 5, 5, 2, 0, 3 },
    { 5, 6, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 2;
  static constexpr int row_placement = 1;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 192;
  static constexpr int padded_OUT_FEAT = 3136;
  static constexpr int IN_FEAT_SLICE = 32;
  static constexpr int OUT_FEAT_SLICE = 448;
  static constexpr int RAW_IN_FEAT_SLICE = 32;
  static constexpr int RAW_OUT_FEAT_SLICE = 439;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
// Each kernel copies four full rows after the memory tile gathers QKV's feature shards.
struct L4Cfg {
  using data_t = int8_t;
  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int ROWS_PER_PORT = 4;
  static constexpr int COLS = 3072;
  static constexpr int ELEMENTS = ROWS_PER_PORT * COLS;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };

  static constexpr int col_placement = 9;
  static constexpr int row_placement = 3;
};
struct L5Cfg {
 static constexpr int CAS_NUM = 4;
 static constexpr int CAS_LENGTH = 1;
 using in1_t = int8_t;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[4] = {
    { -1, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 }
  };

 using in2_t = int32_t;
  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[4] = {
    { 0, 0, 1, 1, -1 },
    { 0, 1, 1, 1, -1 },
    { 0, 2, 1, 1, -1 },
    { 0, 3, 1, 1, -1 }
  };

 using out1_t = int8_t;
  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[4] = {
    { 0, 0, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 0, 3, 2, 0, 3 }
  };

 using out2_t = int32_t;
  inline static constexpr aie4ml_buffer_location OUT2_BUFFER_LOCATIONS[4] = {
    { 0, 0, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 0, 3, 2, 0, 3 }
  };

 static constexpr int32_t BIAS[48]={ -42, 793, -844, -849, -388, 432, 240, -702, 710, 540, 990, -491, -588, -241, -471, -1343, -153, -791, -775, 453, 547, 1144, -228, 779, -1871, 101, 126, -246, 490, -911, 1393, 578, -300, -387, 184, 261, 74, 126, -398, 267, -851, 324, 31, 442, 1029, 97, -897, 358 };
 static constexpr uint16_t EXP_LUT[256]={ 32768, 30783, 28918, 27166, 25520, 23974, 22521, 21157, 19875, 18671, 17539, 16477, 15479, 14541, 13660, 12832, 12055, 11324, 10638, 9994, 9388, 8819, 8285, 7783, 7312, 6869, 6452, 6061, 5694, 5349, 5025, 4721, 4435, 4166, 3914, 3676, 3454, 3244, 3048, 2863, 2690, 2527, 2374, 2230, 2095, 1968, 1849, 1737, 1631, 1533, 1440, 1352, 1271, 1194, 1121, 1053, 990, 930, 873, 820, 771, 724, 680, 639, 600, 564, 530, 498, 467, 439, 412, 387, 364, 342, 321, 302, 283, 266, 250, 235, 221, 207, 195, 183, 172, 162, 152, 143, 134, 126, 118, 111, 104, 98, 92, 86, 81, 76, 72, 67, 63, 59, 56, 52, 49, 46, 43, 41, 38, 36, 34, 32, 30, 28, 26, 25, 23, 22, 21, 19, 18, 17, 16, 15, 14, 13, 12, 12, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
 static constexpr int col_placement=10;
 static constexpr int row_placement=4;
};
struct L6Cfg {
 static constexpr int CAS_NUM = 4;
 static constexpr int CAS_LENGTH = 1;
 using in1_t = int8_t;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[4] = {
    { -1, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 }
  };

 using in2_t = int32_t;
  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[4] = {
    { 0, 0, 1, 1, -1 },
    { 0, 1, 1, 1, -1 },
    { 0, 2, 1, 1, -1 },
    { 0, 3, 1, 1, -1 }
  };

 using out1_t = uint8_t;
  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[4] = {
    { 0, 0, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 0, 3, 2, 0, 3 }
  };

 static constexpr int32_t BIAS[48]={ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
 static constexpr uint16_t EXP_LUT[256]={ 32768, 30783, 28918, 27166, 25520, 23974, 22521, 21157, 19875, 18671, 17539, 16477, 15479, 14541, 13660, 12832, 12055, 11324, 10638, 9994, 9388, 8819, 8285, 7783, 7312, 6869, 6452, 6061, 5694, 5349, 5025, 4721, 4435, 4166, 3914, 3676, 3454, 3244, 3048, 2863, 2690, 2527, 2374, 2230, 2095, 1968, 1849, 1737, 1631, 1533, 1440, 1352, 1271, 1194, 1121, 1053, 990, 930, 873, 820, 771, 724, 680, 639, 600, 564, 530, 498, 467, 439, 412, 387, 364, 342, 321, 302, 283, 266, 250, 235, 221, 207, 195, 183, 172, 162, 152, 143, 134, 126, 118, 111, 104, 98, 92, 86, 81, 76, 72, 67, 63, 59, 56, 52, 49, 46, 43, 41, 38, 36, 34, 32, 30, 28, 26, 25, 23, 22, 21, 19, 18, 17, 16, 15, 14, 13, 12, 12, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
 static constexpr int col_placement=11;
 static constexpr int row_placement=4;
};
struct L7Cfg {
 static constexpr int CAS_NUM = 4;
 static constexpr int CAS_LENGTH = 1;
 using in1_t = int8_t;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[4] = {
    { -1, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 }
  };

 using in2_t = uint8_t;
  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[4] = {
    { -1, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 }
  };

 using in3_t = int32_t;
  inline static constexpr aie4ml_buffer_location IN3_BUFFER_LOCATIONS[4] = {
    { 0, 0, 1, 1, -1 },
    { 0, 1, 1, 1, -1 },
    { 0, 2, 1, 1, -1 },
    { 0, 3, 1, 1, -1 }
  };

 using out1_t = int8_t;
  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[4] = {
    { 0, 0, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 0, 3, 2, 0, 3 }
  };

 static constexpr int32_t BIAS[48]={ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
 static constexpr uint16_t EXP_LUT[256]={ 32768, 30783, 28918, 27166, 25520, 23974, 22521, 21157, 19875, 18671, 17539, 16477, 15479, 14541, 13660, 12832, 12055, 11324, 10638, 9994, 9388, 8819, 8285, 7783, 7312, 6869, 6452, 6061, 5694, 5349, 5025, 4721, 4435, 4166, 3914, 3676, 3454, 3244, 3048, 2863, 2690, 2527, 2374, 2230, 2095, 1968, 1849, 1737, 1631, 1533, 1440, 1352, 1271, 1194, 1121, 1053, 990, 930, 873, 820, 771, 724, 680, 639, 600, 564, 530, 498, 467, 439, 412, 387, 364, 342, 321, 302, 283, 266, 250, 235, 221, 207, 195, 183, 172, 162, 152, 143, 134, 126, 118, 111, 104, 98, 92, 86, 81, 76, 72, 67, 63, 59, 56, 52, 49, 46, 43, 41, 38, 36, 34, 32, 30, 28, 26, 25, 23, 22, 21, 19, 18, 17, 16, 15, 14, 13, 12, 12, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
 static constexpr int col_placement=11;
 static constexpr int row_placement=0;
};
struct L8Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 8; static constexpr int CAS_NUM = 3;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = true;
  static constexpr bool USE_RELU = false;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 7;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[24] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { 3, 0, 2, 0, 3 },
    { 4, 0, 2, 0, 3 },
    { 5, 0, 2, 0, 3 },
    { 6, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 4, 1, 2, 0, 3 },
    { 5, 1, 2, 0, 3 },
    { 6, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 4, 2, 2, 0, 3 },
    { 5, 2, 2, 0, 3 },
    { 6, 2, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[3] = {
    { 7, 0, 2, 0, 3 },
    { 7, 1, 2, 0, 3 },
    { 7, 2, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 13;
  static constexpr int row_placement = 0;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 1024;
  static constexpr int padded_OUT_FEAT = 192;
  static constexpr int IN_FEAT_SLICE = 128;
  static constexpr int OUT_FEAT_SLICE = 64;
  static constexpr int RAW_IN_FEAT_SLICE = 128;
  static constexpr int RAW_OUT_FEAT_SLICE = 64;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
// One configuration per logical dynamic-affine op. All dimensions, precisions,
// shifts and buffer placements come from its resolved AIE4ML implementation.
struct L9Cfg {
  using x_t = int8_t;
  using gain_t = int8_t;
  using shift_t = int8_t;
  using result_t = int8_t;
  using acc_scalar_t = acc32;

  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int VEC_SIZE = 64;
  static constexpr int TILE_ELEMENTS = 768;

  // Every input is a runtime tensor: no modulation vector is compiled in.
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location IN3_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };


  // X_q * G_q has frac(X)+frac(G) fractional bits. Shift B_q into
  // that domain before adding, then round once into the output domain.
  static constexpr int BIAS_SHIFT = 6;
  static constexpr int OUTPUT_SHIFT = 6;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif

  static constexpr int col_placement = 20;
  static constexpr int row_placement = 3;
};
struct L10Cfg {
  using input_t  = int8_t;
  using output_t = int8_t;
  using acc_scalar_t = acc32;
  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int ROWS = 4;
  static constexpr int COLS = 192;
  static constexpr int VEC  = 32;
  static constexpr int GAMMA_SHIFT = 14;
  static constexpr int BETA_FRAC   = 14;
  static constexpr int SCALE_FRAC  = 14;
  static constexpr int MEAN_FRAC   = 6;
  static constexpr int OUT_SHIFT   = 4;
  static constexpr int EPS_Q0      = 1;
  static constexpr bool LAYOUT_TILED = true;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };

  static constexpr int  MICROTILE_OUTER = 4;
  static constexpr int  MICROTILE_INNER = 8;
  static constexpr bool TRANSPOSE_INPUT = false;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
  static constexpr int col_placement = 17;
  static constexpr int row_placement = 3;
};
// One configuration per logical dynamic-affine op. All dimensions, precisions,
// shifts and buffer placements come from its resolved AIE4ML implementation.
struct L11Cfg {
  using x_t = int8_t;
  using gain_t = int8_t;
  using shift_t = int8_t;
  using result_t = int8_t;
  using acc_scalar_t = acc32;

  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int VEC_SIZE = 64;
  static constexpr int TILE_ELEMENTS = 768;

  // Every input is a runtime tensor: no modulation vector is compiled in.
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location IN3_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };


  // X_q * G_q has frac(X)+frac(G) fractional bits. Shift B_q into
  // that domain before adding, then round once into the output domain.
  static constexpr int BIAS_SHIFT = 4;
  static constexpr int OUTPUT_SHIFT = 5;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif

  static constexpr int col_placement = 18;
  static constexpr int row_placement = 3;
};
struct L12Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 4; static constexpr int CAS_NUM = 8;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = true;
  static constexpr bool USE_RELU = true;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 7;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[32] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 1, 3, 2, 0, 3 },
    { 2, 3, 2, 0, 3 },
    { -1, 4, 2, 0, 3 },
    { 0, 4, 2, 0, 3 },
    { 1, 4, 2, 0, 3 },
    { 2, 4, 2, 0, 3 },
    { -1, 5, 2, 0, 3 },
    { 0, 5, 2, 0, 3 },
    { 1, 5, 2, 0, 3 },
    { 2, 5, 2, 0, 3 },
    { -1, 6, 2, 0, 3 },
    { 0, 6, 2, 0, 3 },
    { 1, 6, 2, 0, 3 },
    { 2, 6, 2, 0, 3 },
    { -1, 7, 2, 0, 3 },
    { 0, 7, 2, 0, 3 },
    { 1, 7, 2, 0, 3 },
    { 2, 7, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[8] = {
    { 3, 0, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 3, 3, 2, 0, 3 },
    { 3, 4, 2, 0, 3 },
    { 3, 5, 2, 0, 3 },
    { 3, 6, 2, 0, 3 },
    { 3, 7, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 22;
  static constexpr int row_placement = 0;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 192;
  static constexpr int padded_OUT_FEAT = 2048;
  static constexpr int IN_FEAT_SLICE = 48;
  static constexpr int OUT_FEAT_SLICE = 256;
  static constexpr int RAW_IN_FEAT_SLICE = 48;
  static constexpr int RAW_OUT_FEAT_SLICE = 256;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
struct L13Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 8; static constexpr int CAS_NUM = 4;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = true;
  static constexpr bool USE_RELU = false;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 7;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[32] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { 3, 0, 2, 0, 3 },
    { 4, 0, 2, 0, 3 },
    { 5, 0, 2, 0, 3 },
    { 6, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 4, 1, 2, 0, 3 },
    { 5, 1, 2, 0, 3 },
    { 6, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 4, 2, 2, 0, 3 },
    { 5, 2, 2, 0, 3 },
    { 6, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 1, 3, 2, 0, 3 },
    { 2, 3, 2, 0, 3 },
    { 3, 3, 2, 0, 3 },
    { 4, 3, 2, 0, 3 },
    { 5, 3, 2, 0, 3 },
    { 6, 3, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[4] = {
    { 7, 0, 2, 0, 3 },
    { 7, 1, 2, 0, 3 },
    { 7, 2, 2, 0, 3 },
    { 7, 3, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 13;
  static constexpr int row_placement = 4;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 2048;
  static constexpr int padded_OUT_FEAT = 192;
  static constexpr int IN_FEAT_SLICE = 256;
  static constexpr int OUT_FEAT_SLICE = 48;
  static constexpr int RAW_IN_FEAT_SLICE = 256;
  static constexpr int RAW_OUT_FEAT_SLICE = 48;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
// One configuration per logical dynamic-affine op. All dimensions, precisions,
// shifts and buffer placements come from its resolved AIE4ML implementation.
struct L14Cfg {
  using x_t = int8_t;
  using gain_t = int8_t;
  using shift_t = int8_t;
  using result_t = int8_t;
  using acc_scalar_t = acc32;

  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int VEC_SIZE = 64;
  static constexpr int TILE_ELEMENTS = 768;

  // Every input is a runtime tensor: no modulation vector is compiled in.
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location IN2_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location IN3_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 1, 2 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };


  // X_q * G_q has frac(X)+frac(G) fractional bits. Shift B_q into
  // that domain before adding, then round once into the output domain.
  static constexpr int BIAS_SHIFT = 6;
  static constexpr int OUTPUT_SHIFT = 6;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif

  static constexpr int col_placement = 27;
  static constexpr int row_placement = 4;
};
struct L15Cfg {
  using input_t  = int8_t;
  using output_t = int8_t;
  using acc_scalar_t = acc32;
  static constexpr int CAS_NUM = 1;
  static constexpr int CAS_LENGTH = 1;
  static constexpr int ROWS = 4;
  static constexpr int COLS = 192;
  static constexpr int VEC  = 32;
  static constexpr int GAMMA_SHIFT = 14;
  static constexpr int BETA_FRAC   = 14;
  static constexpr int SCALE_FRAC  = 14;
  static constexpr int MEAN_FRAC   = 6;
  static constexpr int OUT_SHIFT   = 4;
  static constexpr int EPS_Q0      = 1;
  static constexpr bool LAYOUT_TILED = true;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[1] = {
    { -1, 0, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[1] = {
    { 0, 0, 2, 0, 3 }
  };

  static constexpr int  MICROTILE_OUTER = 4;
  static constexpr int  MICROTILE_INNER = 8;
  static constexpr bool TRANSPOSE_INPUT = false;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
  static constexpr int col_placement = 27;
  static constexpr int row_placement = 5;
};
struct L16Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 6; static constexpr int CAS_NUM = 4;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = true;
  static constexpr bool USE_RELU = true;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 10;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[24] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { 3, 0, 2, 0, 3 },
    { 4, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 4, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 4, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 1, 3, 2, 0, 3 },
    { 2, 3, 2, 0, 3 },
    { 3, 3, 2, 0, 3 },
    { 4, 3, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[4] = {
    { 5, 0, 2, 0, 3 },
    { 5, 1, 2, 0, 3 },
    { 5, 2, 2, 0, 3 },
    { 5, 3, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 27;
  static constexpr int row_placement = 0;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 192;
  static constexpr int padded_OUT_FEAT = 2048;
  static constexpr int IN_FEAT_SLICE = 32;
  static constexpr int OUT_FEAT_SLICE = 512;
  static constexpr int RAW_IN_FEAT_SLICE = 32;
  static constexpr int RAW_OUT_FEAT_SLICE = 512;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
struct L17Cfg {
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 4; static constexpr int CAS_NUM = 6;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = true;
  static constexpr bool USE_RELU = false;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 10;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[24] = {
    { -1, 0, 2, 0, 3 },
    { 0, 0, 2, 0, 3 },
    { 1, 0, 2, 0, 3 },
    { 2, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 1, 1, 2, 0, 3 },
    { 2, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 1, 2, 2, 0, 3 },
    { 2, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 1, 3, 2, 0, 3 },
    { 2, 3, 2, 0, 3 },
    { -1, 4, 2, 0, 3 },
    { 0, 4, 2, 0, 3 },
    { 1, 4, 2, 0, 3 },
    { 2, 4, 2, 0, 3 },
    { -1, 5, 2, 0, 3 },
    { 0, 5, 2, 0, 3 },
    { 1, 5, 2, 0, 3 },
    { 2, 5, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[6] = {
    { 3, 0, 2, 0, 3 },
    { 3, 1, 2, 0, 3 },
    { 3, 2, 2, 0, 3 },
    { 3, 3, 2, 0, 3 },
    { 3, 4, 2, 0, 3 },
    { 3, 5, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 34;
  static constexpr int row_placement = 0;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 2048;
  static constexpr int padded_OUT_FEAT = 192;
  static constexpr int IN_FEAT_SLICE = 512;
  static constexpr int OUT_FEAT_SLICE = 32;
  static constexpr int RAW_IN_FEAT_SLICE = 512;
  static constexpr int RAW_OUT_FEAT_SLICE = 32;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
