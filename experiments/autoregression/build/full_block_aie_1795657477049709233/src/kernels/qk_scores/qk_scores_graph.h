#pragma once

#include <adf.h>
#include "buffer_location.h"
#include "parameters.h"
#include "qk_scores.h"

using namespace adf;

template<typename ConfigT>
class qk_scores_graph : public graph {
public:
  static constexpr int C = ConfigT::CAS_NUM;
  input_port in1[3 * C];
  output_port out1[C];
  kernel kk[C];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int c = 0; c < C; ++c) {
      const int tileCol = COL_START;
      const int tileRow = ROW_START + c;
      adf::location<adf::kernel>(kk[c]) = adf::tile(tileCol, tileRow);
      adf::location<adf::stack>(kk[c]) = adf::bank(tileCol, tileRow, AIE4ML_STACK_BANK);
      for (int t = 0; t < 3; ++t)
        pin_buffer(kk[c].in[t], ConfigT::IN1_BUFFER_LOCATIONS[3 * c + t], COL_START, ROW_START);
      pin_buffer(kk[c].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[c], COL_START, ROW_START);
    }
  }

  qk_scores_graph()
  {
    for (int c = 0; c < C; ++c) {
      kk[c] = kernel::create_object<qk_scores_kernel<ConfigT>>();
      source(kk[c]) = "qk_scores.cpp";
      runtime<ratio>(kk[c]) = 1.0;
      for (int t = 0; t < 3; ++t) {
        // Ports 1 and 2 each live in one local bank (see buffer_locations).
        // They must explicitly be single buffered before ADF accepts that
        // one-bank placement. Port 0 retains its neighbouring ping/pong.
        if (t != 0) single_buffer(kk[c].in[t]);
        connect<>(in1[3 * c + t], kk[c].in[t]);
        dimensions(kk[c].in[t]) = {ConfigT::QKV_COLS};
      }
      connect<>(kk[c].out[0], out1[c]);
      dimensions(kk[c].out[0]) = {ConfigT::SCORE_COLS};
    }
  }
};