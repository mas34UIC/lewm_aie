#include "qk_scores.h"

#include <aie_api/aie.hpp>
#include <cstdint>

template<typename ConfigT>
void qk_scores_kernel<ConfigT>::run(input_buffer<qkv_t>& token0,
                                    input_buffer<qkv_t>& token1,
                                    input_buffer<qkv_t>& token2,
                                    output_buffer<result_t>& scores)
{
  static_assert(ConfigT::TOKENS == 3 && ConfigT::HEADS == 16 && ConfigT::HEAD_DIM == 64,
                "this prototype implements three tokens, sixteen 64-wide heads");
  static_assert(ConfigT::QKV_COLS == 3 * ConfigT::HEADS * ConfigT::HEAD_DIM,
                "the QKV feature layout is [all Q, all K, all V]");
  static_assert(ConfigT::SCORE_COLS == ConfigT::HEADS * 3 * 3,
                "scores are stored [head, query, key] per candidate");
  static_assert(ConfigT::OUTPUT_SHIFT >= 0 && ConfigT::OUTPUT_SHIFT <= 30,
                "score requantization needs an integer right shift");

  const qkv_t* row[3] = {token0.data(), token1.data(), token2.data()};
  result_t* __restrict out = scores.data();
  constexpr int CHUNK = ConfigT::HEADS * ConfigT::HEAD_DIM;

  for (int h = 0; h < ConfigT::HEADS; ++h) {
    for (int qi = 0; qi < ConfigT::TOKENS; ++qi) {
      for (int kj = 0; kj < ConfigT::TOKENS; ++kj) {
        const qkv_t* __restrict q = row[qi] + h * ConfigT::HEAD_DIM;
        const qkv_t* __restrict k = row[kj] + CHUNK + h * ConfigT::HEAD_DIM;
        // Load all 64 signed int8 lanes at once. mul performs lane-wise int8
        // multiplication into a *32-bit accumulator per lane*; the operands
        // are never widened to int32 before multiplication. Convert the
        // products to int32 at shift 0 before their horizontal reduction.
        // Vitis 2026.1.1's x86 implementation cannot reduce an acc32 directly.
        const aie::vector<qkv_t, ConfigT::HEAD_DIM> qv =
            aie::load_v<ConfigT::HEAD_DIM>(q);
        const aie::vector<qkv_t, ConfigT::HEAD_DIM> kv =
            aie::load_v<ConfigT::HEAD_DIM>(k);
        const aie::accum<acc32, ConfigT::HEAD_DIM> products = aie::mul<acc32>(qv, kv);
        const aie::vector<int32_t, ConfigT::HEAD_DIM> wide_products =
            products.template to_vector<int32_t>(0);
        const int32_t sum = aie::reduce_add(wide_products);
        // |sum| <= 64*128*128 = 2^20, so even its absolute value fits int32.
        // Keep the rounding arithmetic in int32 as well: OUTPUT_SHIFT <= 30
        // makes both mask and half representable. This avoids 64-bit scalar
        // arithmetic for every score while retaining ties-to-even exactly.
        // Signed shift with ONNX RND_CONV (ties-to-even). Keep the arithmetic
        // directly in run so the source presents one straightforward
        // out-of-line templated kernel definition to the AIE compiler.
        int32_t code;
        if constexpr (ConfigT::OUTPUT_SHIFT == 0) {
          code = sum;
        } else {
          const int32_t mag = sum < 0 ? -sum : sum;
          const int32_t mask = (int32_t(1) << ConfigT::OUTPUT_SHIFT) - 1;
          int32_t base = mag >> ConfigT::OUTPUT_SHIFT;
          const int32_t rest = mag & mask;
          const int32_t half = int32_t(1) << (ConfigT::OUTPUT_SHIFT - 1);
          if (rest > half || (rest == half && (base & 1))) ++base;
          code = sum < 0 ? -base : base;
        }
        if (code > 127) code = 127;
        if (code < -128) code = -128;
        out[(h * ConfigT::TOKENS + qi) * ConfigT::TOKENS + kj] =
            static_cast<result_t>(code);
      }
    }
  }
}
