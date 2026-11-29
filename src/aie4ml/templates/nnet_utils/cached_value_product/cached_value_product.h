#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"
using namespace adf;
template<typename ConfigT> class cached_value_product_kernel {
 int8_t (&state)[ConfigT::STATE_BYTES];
 int prefix_version=0;
 int steps[2]={0,0};
public:
 cached_value_product_kernel(int8_t (&storage)[ConfigT::STATE_BYTES]);
 void run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, input_buffer<typename ConfigT::in3_t>& in3, output_buffer<typename ConfigT::out1_t>& out1);
 static void registerKernelClass() { REGISTER_FUNCTION(cached_value_product_kernel::run); REGISTER_PARAMETER(state); }
};
