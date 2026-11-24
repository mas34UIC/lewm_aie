#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"
using namespace adf;
template<typename ConfigT> class cached_value_product_kernel {
 int8_t (&state)[4096];
public:
 cached_value_product_kernel(int8_t (&storage)[4096]) : state(storage) { aie::set_rounding(aie::rounding_mode::conv_even); aie::set_saturation(aie::saturation_mode::saturate); }
 void run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, input_buffer<typename ConfigT::in3_t>& in3, output_buffer<typename ConfigT::out1_t>& out1);
 static void registerKernelClass() { REGISTER_FUNCTION(cached_value_product_kernel::run); REGISTER_PARAMETER(state); }
};
