#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"
using namespace adf;
template<typename ConfigT> class masked_softmax_kernel {
public:
 masked_softmax_kernel() = default;
 void run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1);
 static void registerKernelClass() { REGISTER_FUNCTION(masked_softmax_kernel::run); }
};
