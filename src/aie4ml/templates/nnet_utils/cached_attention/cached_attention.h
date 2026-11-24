#pragma once
#include <adf.h>
#include <cstdint>
#include "parameters.h"
using namespace adf;

template<typename ConfigT>
class cached_attention_kernel {
  // Keep the constructor's array type concrete: Vitis 2026.1.1 emitted
  // dummyRef<void>() for the ConfigT-dependent array-reference argument.
  // This variant is deliberately fixed at two 4096-byte group slots.
  static_assert(ConfigT::CACHE_BYTES == 8192, "two groups of two K/V tokens per lane");
  int8_t (&state)[8192];
  int length[2] = {0,0};
  bool active[2] = {false,false};
public:
  cached_attention_kernel(int8_t (&storage)[8192]) : state(storage) {}
  void run(input_buffer<typename ConfigT::qkv_t>& qkv,
           input_buffer<int32_t>& control, output_buffer<typename ConfigT::result_t>& output);
  static void registerKernelClass() {
    REGISTER_FUNCTION(cached_attention_kernel::run);
    REGISTER_PARAMETER(state);
  }
};
