#include "causal_softmax.h"

#include <cstdint>
#include "../attention_common/softmax.h"

template<typename ConfigT>
void causal_softmax_kernel<ConfigT>::run(input_buffer<score_t>& scores,
                                         output_buffer<probability_t>& probabilities)
{
  static_assert(ConfigT::TOKENS == 3 && ConfigT::HEADS == 16 && ConfigT::COLS == 144,
                "this prototype implements [16 heads, 3 queries, 3 keys] per candidate");
  const score_t* __restrict src = scores.data();
  probability_t* __restrict dst = probabilities.data();
  constexpr int T = ConfigT::TOKENS;

  for (int h = 0; h < ConfigT::HEADS; ++h) {
    for (int qi = 0; qi < T; ++qi) {
      const int offset = (h * T + qi) * T;

      // Future keys are never part of the max, the denominator or the output.
      lewm_softmax_row(src + offset, dst + offset, qi + 1, ConfigT::EXP_LUT);
      for (int kj = qi + 1; kj < T; ++kj)
        dst[offset + kj] = static_cast<probability_t>(0);
    }
  }
}