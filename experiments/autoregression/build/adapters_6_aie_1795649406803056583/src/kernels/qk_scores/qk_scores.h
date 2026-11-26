#pragma once

#include <adf.h>
#include <cstdint>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class qk_scores_kernel {
public:
  using qkv_t = typename ConfigT::qkv_t;
  using result_t = typename ConfigT::result_t;

  // Three successive rows are the three tokens of exactly one candidate.
  // Each row retains the fused [Q(1024), K(1024), V(1024)] layout.
  void run(input_buffer<qkv_t>& token0,
           input_buffer<qkv_t>& token1,
           input_buffer<qkv_t>& token2,
           output_buffer<result_t>& scores);

  static void registerKernelClass() { REGISTER_FUNCTION(qk_scores_kernel::run); }
};