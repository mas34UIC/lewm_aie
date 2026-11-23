#include "causal_softmax.h"

#include <cstdint>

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
      int32_t maximum = -128;
      for (int kj = 0; kj <= qi; ++kj) {
        const int32_t code = static_cast<int32_t>(src[offset + kj]);
        if (code > maximum) maximum = code;
      }

      uint32_t exponentials[T] = {0, 0, 0};
      uint32_t denominator = 0;
      for (int kj = 0; kj <= qi; ++kj) {
        const int32_t gap = maximum - static_cast<int32_t>(src[offset + kj]);
        // Both operands are int8 codes, so 0 <= gap <= 255. At least one
        // valid element has gap 0 and LUT[0] = 32768; denominator cannot be 0.
        const uint32_t e = ConfigT::EXP_LUT[gap];
        exponentials[kj] = e;
        denominator += e;
      }

  // denominator is shared by the valid entries in this query row.
  // At least one LUT entry is EXP_LUT[0] == 32768, so it is nonzero.
  constexpr uint32_t RECIP_UNIT = 1u << 23;
  const uint32_t reciprocal = RECIP_UNIT / denominator;

  for (int kj = 0; kj <= qi; ++kj) {
      const uint32_t numerator = exponentials[kj] * 256u;

      // This estimate is either the exact floor(numerator / denominator)
      // or one below it. Correct it without another division.
      uint32_t code = (numerator * reciprocal) >> 23;
      if ((code + 1u) * denominator <= numerator) {
          ++code;
      }

      const uint32_t remainder = numerator - code * denominator;
      if (2u * remainder > denominator ||
          (2u * remainder == denominator && (code & 1u))) {
          ++code;
      }

      dst[offset + kj] = static_cast<probability_t>(
          code > 255u ? 255u : code
      );
  }
      for (int kj = qi + 1; kj < T; ++kj)
        dst[offset + kj] = static_cast<probability_t>(0);
    }
  }
}