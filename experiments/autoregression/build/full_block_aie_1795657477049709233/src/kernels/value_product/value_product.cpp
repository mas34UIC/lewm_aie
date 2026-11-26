#include "value_product.h"

template<typename ConfigT>
value_product_kernel<ConfigT>::value_product_kernel()
{
  // The accumulator-to-int8 conversion must match ONNX QuantizeLinear.
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
}

template<typename ConfigT>
void value_product_kernel<ConfigT>::run(input_buffer<qkv_t>& token0,
                                         input_buffer<qkv_t>& token1,
                                         input_buffer<qkv_t>& token2,
                                         input_buffer<probability_t>& probabilities,
                                         output_buffer<result_t>& output)
{
  static_assert(ConfigT::TOKENS == 3 && ConfigT::HEADS == 16 && ConfigT::HEAD_DIM == 64,
                "prototype computes [16,3,3] @ [16,3,64]");
  static_assert(ConfigT::QKV_COLS == 3 * ConfigT::HEADS * ConfigT::HEAD_DIM,
                "QKV rows contain contiguous Q, K and V feature chunks");
  static_assert(ConfigT::PROBABILITY_COLS == ConfigT::HEADS * 3 * 3,
                "probability row is laid out [head, query, key]");
  static_assert(ConfigT::OUTPUT_COLS == ConfigT::HEADS * ConfigT::HEAD_DIM,
                "output rows contain concatenated heads");
  static_assert(ConfigT::OUTPUT_SHIFT >= 0 && ConfigT::OUTPUT_SHIFT <= 30,
                "output requantization needs an integer right shift");

  constexpr int D = ConfigT::HEAD_DIM;
  constexpr int T = ConfigT::TOKENS;
  constexpr int V_OFFSET = 2 * ConfigT::HEADS * D;
  const qkv_t* rows[T] = {token0.data(), token1.data(), token2.data()};
  const probability_t* __restrict p = probabilities.data();
  result_t* __restrict y = output.data();

  for (int h = 0; h < ConfigT::HEADS; ++h) {
    // Each value vector is reused by all three queries in this head.
    const aie::vector<int16_t, D> v0 = aie::unpack(
        aie::load_v<D>(rows[0] + V_OFFSET + h * D));
    const aie::vector<int16_t, D> v1 = aie::unpack(
        aie::load_v<D>(rows[1] + V_OFFSET + h * D));
    const aie::vector<int16_t, D> v2 = aie::unpack(
        aie::load_v<D>(rows[2] + V_OFFSET + h * D));

    for (int qi = 0; qi < T; ++qi) {
      const probability_t* __restrict weights = p + (h * T + qi) * T;
      // Widen the signed V codes before multiplying by unsigned probabilities
      // (0..255). Keep three products in 32-bit accumulator lanes; there is
      // no intermediate int8 rounding or saturation between keys.
      const auto p0 = aie::broadcast<int16_t, D>(static_cast<int16_t>(weights[0]));
      const auto p1 = aie::broadcast<int16_t, D>(static_cast<int16_t>(weights[1]));
      const auto p2 = aie::broadcast<int16_t, D>(static_cast<int16_t>(weights[2]));
      auto acc = aie::mul<acc32>(v0, p0);
      acc = aie::mac(acc, v1, p1);
      acc = aie::mac(acc, v2, p2);
      aie::store_v(y + qi * ConfigT::OUTPUT_COLS + h * D,
                   acc.template to_vector<result_t>(ConfigT::OUTPUT_SHIFT));
    }
  }
}