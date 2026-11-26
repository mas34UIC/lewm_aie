#include "qkv_repack.h"

template<typename ConfigT>
void qkv_repack_kernel<ConfigT>::run(input_buffer<data_t>& in, output_buffer<data_t>& out)
{
  static_assert(ConfigT::ELEMENTS % 64 == 0, "copy requires whole 64-byte vectors");
  const data_t* __restrict src = in.data();
  data_t* __restrict dst = out.data();
  for (int i = 0; i < ConfigT::ELEMENTS; i += 64)
    chess_prepare_for_pipelining
  {
    aie::store_v(dst + i, aie::load_v<64>(src + i));
  }
}