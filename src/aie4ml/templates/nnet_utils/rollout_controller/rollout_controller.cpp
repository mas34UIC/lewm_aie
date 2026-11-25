#include "rollout_controller.h"
#include "rollout_seeds.h"

void rollout_controller::run(input_stream<int32>* feedback, output_stream<int32>* forward) {
  // Streaming inputs intentionally avoid acquiring a feedback buffer before emitting.
  for (int i = 0; i < 32; ++i) {
    int32_t value = iteration < 3 ? rollout_seeds[iteration*32+i] : previous[i];
    writeincr(forward, value);
  }
  for (int i = 0; i < 32; ++i) {
    previous[i] = readincr(feedback);
  }
  ++iteration;
}
