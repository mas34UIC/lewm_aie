#pragma once

#include <adf.h>
#include <vector>
#include "buffer_location.h"
#include "parameters.h"
#include "cached_attention.h"

using namespace adf;

template<typename ConfigT>
class cached_attention_graph : public graph {
public:
  static constexpr int C = ConfigT::CAS_NUM;
  input_port in1[C];
  input_port in2[C];
  output_port out1[C];
  kernel kk[C];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int c = 0; c < C; ++c) {
      const int tileCol = COL_START;
      const int tileRow = ROW_START + c;
      adf::location<adf::kernel>(kk[c]) = adf::tile(tileCol, tileRow);
      adf::location<adf::stack>(kk[c]) = adf::bank(tileCol, tileRow, AIE4ML_STACK_BANK);
      pin_buffer(kk[c].in[0], ConfigT::IN1_BUFFER_LOCATIONS[c], COL_START, ROW_START);
      adf::location<adf::parameter>(kk[c].param[0]) = adf::bank(tileCol, tileRow, 2);
      pin_buffer(kk[c].in[1], ConfigT::IN2_BUFFER_LOCATIONS[c], COL_START, ROW_START);
      pin_buffer(kk[c].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[c], COL_START, ROW_START);
    }
  }

  cached_attention_graph()
  {
    for (int c = 0; c < C; ++c) {
      // UG1603, C++ Kernel Class Support: vector supplies initial values for
      // the registered array reference; ADF allocates a separate array per
      // kernel. This is graph construction, not a runtime cache allocation.
      kk[c] = kernel::create_object<cached_attention_kernel<ConfigT>>(
          std::vector<int8_t>(ConfigT::CACHE_BYTES, 0));
      source(kk[c]) = "cached_attention.cpp";
      runtime<ratio>(kk[c]) = 1.0;
      connect<>(in1[c], kk[c].in[0]);
      dimensions(kk[c].in[0]) = {3072};
      single_buffer(kk[c].in[1]);
      connect<>(in2[c], kk[c].in[1]);
      dimensions(kk[c].in[1]) = {2};
      connect<>(kk[c].out[0], out1[c]);
      dimensions(kk[c].out[0]) = {1024};
    }
  }
};
