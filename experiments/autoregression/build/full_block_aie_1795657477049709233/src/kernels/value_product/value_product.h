#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include <cstdint>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class value_product_kernel {
public:
  using qkv_t = typename ConfigT::qkv_t;
  using probability_t = typename ConfigT::probability_t;
  using result_t = typename ConfigT::result_t;

  value_product_kernel();

  void run(input_buffer<qkv_t>& token0,
           input_buffer<qkv_t>& token1,
           input_buffer<qkv_t>& token2,
           input_buffer<probability_t>& probabilities,
           output_buffer<result_t>& output);

  static void registerKernelClass() { REGISTER_FUNCTION(value_product_kernel::run); }
};