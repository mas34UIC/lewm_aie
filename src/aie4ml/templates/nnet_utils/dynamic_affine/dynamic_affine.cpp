#include "dynamic_affine.h"

using namespace adf;

template<typename ConfigT>
dynamic_affine_kernel<ConfigT>::dynamic_affine_kernel()
{
  // The accumulator-to-vector conversion below observes these settings.
  aie::set_rounding(ConfigT::ROUNDING);
  aie::set_saturation(ConfigT::SATURATION);
}

template<typename ConfigT>
void dynamic_affine_kernel<ConfigT>::run(
    input_buffer<x_t>& x,
    input_buffer<gain_t>& gain,
    input_buffer<shift_t>& shift,
    output_buffer<result_t>& out)
{
  const x_t* __restrict x_ptr = x.data();
  const gain_t* __restrict gain_ptr = gain.data();
  const shift_t* __restrict shift_ptr = shift.data();
  result_t* __restrict out_ptr = out.data();

  constexpr int VEC = ConfigT::VEC_SIZE;
  static_assert(VEC > 0 && ConfigT::TILE_ELEMENTS % VEC == 0,
                "dynamic affine requires a whole number of vectors per tile");
  static_assert(ConfigT::BIAS_SHIFT >= 0 && ConfigT::OUTPUT_SHIFT >= 0,
                "dynamic affine needs nonnegative fixed-point alignment shifts");
  constexpr int iters = ConfigT::TILE_ELEMENTS / VEC;

  for (int i = 0; i < iters; ++i)
    chess_prepare_for_pipelining
  {
    const aie::vector<x_t, VEC> vx = aie::load_v<VEC>(x_ptr);
    const aie::vector<gain_t, VEC> vg = aie::load_v<VEC>(gain_ptr);
    const aie::vector<shift_t, VEC> vb = aie::load_v<VEC>(shift_ptr);
    x_ptr += VEC;
    gain_ptr += VEC;
    shift_ptr += VEC;

    // Both terms now occupy the product's fractional domain. In particular,
    // there is no int8 conversion between multiplication and addition.
    auto product = aie::mul<acc_scalar_t>(vx, vg);
    auto aligned_bias = aie::from_vector<acc_scalar_t>(vb, ConfigT::BIAS_SHIFT);
    auto combined = aie::add(product, aligned_bias);

    // The only narrowing step: configured rounding followed by saturation.
    aie::store_v(out_ptr, aie::to_vector<result_t>(combined, ConfigT::OUTPUT_SHIFT));
    out_ptr += VEC;
  }
}