#include "rollout_controller.h"
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "rollout_seeds.h"

void rollout_controller::run(input_stream<int8>* feedback, output_stream<int8>* forward) {
  // Streaming inputs intentionally avoid acquiring a feedback buffer before emitting.
  const int8* frame = iteration < 3 ? rollout_seeds + iteration*128 : previous;
  for (int i = 0; i < 128; i += 16) {
    auto value = aie::load_v<16>(frame + i);
    writeincr(forward, value);
  }
  for (int i = 0; i < 128; i += 16) {
    auto value = readincr_v<16>(feedback);
    aie::store_v(previous + i, value);
  }
  ++iteration;
}
