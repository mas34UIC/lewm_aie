#pragma once

#include <adf.h>
#include <cstdint>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class causal_softmax_kernel {
public:
  using score_t = typename ConfigT::score_t;
  using probability_t = typename ConfigT::probability_t;
  void run(input_buffer<score_t>& scores, output_buffer<probability_t>& probabilities);
  static void registerKernelClass() { REGISTER_FUNCTION(causal_softmax_kernel::run); }
};