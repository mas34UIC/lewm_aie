#pragma once
#include <adf.h>
#include "rollout_config.h"

// One input/output stream pair; seed injection breaks the cyclic dependency.
class rollout_controller {
  int iteration = 0;
  alignas(32) int8 previous[ROLLOUT_ELEMENTS] = {};
public:
  void run(input_stream<int8>* feedback, output_stream<int8>* forward);
  static void registerKernelClass() { REGISTER_FUNCTION(rollout_controller::run); }
};
