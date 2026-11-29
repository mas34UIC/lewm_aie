#include "rollout_controller.h"
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include "rollout_seeds.h"

void rollout_controller::run(input_stream<int8>* feedback, output_stream<int8>* forward) {
  // Streaming inputs intentionally avoid acquiring a feedback buffer before emitting.
  const int seed = rollout_seed_schedule[iteration];
  const int8* frame = seed >= 0 ? rollout_seeds + seed*ROLLOUT_ELEMENTS : previous;
  for (int i = 0; i < ROLLOUT_ELEMENTS; i += 16) {
    auto value = aie::load_v<16>(frame + i);
    writeincr(forward, value);
  }
#if defined(__AIENGINE__)
  // Dense cannot respond until its full input buffer arrives. Do not schedule
  // the final write with the first blocking feedback read (UG1603, Scheduling
  // Separator): a stalled read would prevent that write from completing.
  chess_separator_scheduler(1);
#endif
  for (int i = 0; i < ROLLOUT_ELEMENTS; i += 16) {
    auto value = readincr_v<16>(feedback);
    aie::store_v(previous + i, value);
  }
  ++iteration;
}
