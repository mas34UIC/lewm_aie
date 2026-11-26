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
  using data_t = int8_t;
  using weight_t = int8_t;
  using result_t = int8_t;
  using bias_t = int32_t;
  static constexpr int CAS_LENGTH = 1; static constexpr int CAS_NUM = 6;
  static constexpr bool PARALLELISM_CONTRACT_OUTER = false;
  static constexpr bool STREAM_IN = false;
  static constexpr bool STREAM_OUT = false;
  static constexpr bool USE_BIAS = false;
  static constexpr bool USE_RELU = false;
  static constexpr bool TRANSPOSE_INPUT = false;
  static constexpr int SHIFT = 6;
  static constexpr int BANK_BYTES = 16384;
  static constexpr bool ALTERNATING_HORIZONTAL = false;
  inline static constexpr aie4ml_buffer_location IN1_BUFFER_LOCATIONS[6] = {
    { -1, 0, 2, 0, 3 },
    { -1, 1, 2, 0, 3 },
    { -1, 2, 2, 0, 3 },
    { -1, 3, 2, 0, 3 },
    { -1, 4, 2, 0, 3 },
    { -1, 5, 2, 0, 3 }
  };

  inline static constexpr aie4ml_buffer_location OUT1_BUFFER_LOCATIONS[6] = {
    { 0, 0, 2, 0, 3 },
    { 0, 1, 2, 0, 3 },
    { 0, 2, 2, 0, 3 },
    { 0, 3, 2, 0, 3 },
    { 0, 4, 2, 0, 3 },
    { 0, 5, 2, 0, 3 }
  };

  static constexpr int M = 4, K = 8, N = 8;
  // Row microtiles per kernel step: 4 (dense_block4x2.cpp), 2 (dense_bias_relu.cpp) or 1 (dense_vector.cpp).
  static constexpr int ROW_BLOCKS = 1;
  static constexpr int col_placement = 5;
  static constexpr int row_placement = 0;
  static constexpr int padded_independent_extent = 4;
  static constexpr int padded_IN_FEAT = 192;
  static constexpr int padded_OUT_FEAT = 192;
  static constexpr int IN_FEAT_SLICE = 192;
  static constexpr int OUT_FEAT_SLICE = 32;
  static constexpr int RAW_IN_FEAT_SLICE = 192;
  static constexpr int RAW_OUT_FEAT_SLICE = 32;
  using acc_scalar_t = acc32;
#if __cplusplus >= 202002L
  static constexpr auto ROUNDING   = aie::rounding_mode::conv_even;
  static constexpr auto SATURATION = aie::saturation_mode::saturate;
#endif
};
