#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"
using namespace adf;
template<typename ConfigT> class cached_qk_kernel {
 int8_t (&state)[4096];
 int length[2]={0,0}; bool active[2]={false,false};
public:
 cached_qk_kernel(int8_t (&storage)[4096]) : state(storage) { aie::set_rounding(aie::rounding_mode::conv_even); aie::set_saturation(aie::saturation_mode::saturate); }
 void run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1, output_buffer<typename ConfigT::out2_t>& out2);
 static void registerKernelClass() { REGISTER_FUNCTION(cached_qk_kernel::run); REGISTER_PARAMETER(state); }
};
