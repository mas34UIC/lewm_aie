#pragma once

#include <adf.h>
#include "buffer_location.h"
#include "parameters.h"
#include "causal_softmax.h"

using namespace adf;

template<typename ConfigT>
class causal_softmax_graph : public graph {
public:
  static constexpr int C = ConfigT::CAS_NUM;
  input_port in1[C];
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
      pin_buffer(kk[c].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[c], COL_START, ROW_START);
    }
  }

  causal_softmax_graph()
  {
    for (int c = 0; c < C; ++c) {
      kk[c] = kernel::create_object<causal_softmax_kernel<ConfigT>>();
      source(kk[c]) = "causal_softmax.cpp";
      runtime<ratio>(kk[c]) = 1.0;
      connect<>(in1[c], kk[c].in[0]);
      dimensions(kk[c].in[0]) = {ConfigT::COLS};
      connect<>(kk[c].out[0], out1[c]);
      dimensions(kk[c].out[0]) = {ConfigT::COLS};
    }
  }
};