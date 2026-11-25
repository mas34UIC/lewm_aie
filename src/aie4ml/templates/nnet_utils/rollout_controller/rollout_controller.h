#pragma once
#include <adf.h>

// One input/output stream pair; seed injection breaks the cyclic dependency.
class rollout_controller {
  int iteration = 0;
  int32_t previous[32] = {};
public:
  void run(input_stream<int32>* feedback, output_stream<int32>* forward);
  static void registerKernelClass() { REGISTER_FUNCTION(rollout_controller::run); }
};
