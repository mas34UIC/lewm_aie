#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include "parameters.h"
using namespace adf;
template<typename ConfigT> class cached_qk_kernel {
 int8_t (&state)[ConfigT::STATE_BYTES];
 int length[2]={0,0}; bool active[2]={false,false};
 int prefix_version=0;
 int steps[2]={0,0};
public:
 // Score rounding/clipping is explicit; no arithmetic-mode setup is needed.
 cached_qk_kernel(int8_t (&storage)[ConfigT::STATE_BYTES]) : state(storage) {}
 void run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1, output_buffer<typename ConfigT::out2_t>& out2);
 static void registerKernelClass() { REGISTER_FUNCTION(cached_qk_kernel::run); REGISTER_PARAMETER(state); }
};
