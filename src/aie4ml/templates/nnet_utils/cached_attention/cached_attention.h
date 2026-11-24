#pragma once
#include <adf.h>
#include <cstdint>
#include "parameters.h"
using namespace adf;

template<typename ConfigT>
class cached_attention_kernel {
  // Registered array reference allows an explicit bank placement for persistent state.
  int8_t (&state)[ConfigT::CACHE_BYTES];
  int length[2] = {0,0};
  bool active[2] = {false,false};
public:
  cached_attention_kernel(int8_t (&storage)[ConfigT::CACHE_BYTES]) : state(storage) {}
  void run(input_buffer<typename ConfigT::qkv_t>& qkv,
           input_buffer<int32_t>& control, output_buffer<typename ConfigT::result_t>& output);
  static void registerKernelClass() {
    REGISTER_FUNCTION(cached_attention_kernel::run);
    REGISTER_PARAMETER(state);
  }
};
