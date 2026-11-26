#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"

using namespace adf;

template<typename ConfigT>
class dynamic_affine_kernel {
public:
  using x_t = typename ConfigT::x_t;
  using gain_t = typename ConfigT::gain_t;
  using shift_t = typename ConfigT::shift_t;
  using result_t = typename ConfigT::result_t;
  using acc_scalar_t = typename ConfigT::acc_scalar_t;

  dynamic_affine_kernel();

  // Port order must match the variant's in[0], in[1], in[2] bindings.
  void run(input_buffer<x_t>& x,
           input_buffer<gain_t>& gain,
           input_buffer<shift_t>& shift,
           output_buffer<result_t>& out);

  static void registerKernelClass() {
    REGISTER_FUNCTION(dynamic_affine_kernel::run);
  }
};