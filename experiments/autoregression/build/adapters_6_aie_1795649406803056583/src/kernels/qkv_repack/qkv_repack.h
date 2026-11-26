#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class qkv_repack_kernel {
public:
  using data_t = typename ConfigT::data_t;

  void run(input_buffer<data_t>& in, output_buffer<data_t>& out);

  static void registerKernelClass() { REGISTER_FUNCTION(qkv_repack_kernel::run); }
};