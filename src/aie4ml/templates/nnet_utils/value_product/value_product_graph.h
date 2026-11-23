#pragma once

#include <adf.h>
#include "buffer_location.h"
#include "parameters.h"
#include "value_product.h"

using namespace adf;

template<typename ConfigT>
class value_product_graph : public graph {
public:
  static constexpr int C = ConfigT::CAS_NUM;
  input_port in1[3 * C];  // Three complete fused-QKV rows per candidate.
  input_port in2[C];      // One flat [head, query, key] probability row.
  output_port out1[C];   // Three [head, feature] rows per candidate.
  kernel kk[C];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int c = 0; c < C; ++c) {
      const int tileCol = COL_START;
      const int tileRow = ROW_START + c;
      adf::location<adf::kernel>(kk[c]) = adf::tile(tileCol, tileRow);
      adf::location<adf::stack>(kk[c]) = adf::bank(tileCol, tileRow, AIE4ML_STACK_BANK);
      for (int t = 0; t < 3; ++t)
        pin_buffer(kk[c].in[t], ConfigT::IN1_BUFFER_LOCATIONS[3*c+t], COL_START, ROW_START);
      pin_buffer(kk[c].in[3], ConfigT::IN2_BUFFER_LOCATIONS[c], COL_START, ROW_START);
      pin_buffer(kk[c].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[c], COL_START, ROW_START);
    }
  }

  value_product_graph()
  {
    for (int c = 0; c < C; ++c) {
      kk[c] = kernel::create_object<value_product_kernel<ConfigT>>();
      source(kk[c]) = "value_product.cpp";
      runtime<ratio>(kk[c]) = 1.0;
      for (int t = 0; t < 3; ++t) {
        // Token 1 and 2 live in a single bank each. Token 0 keeps ping/pong.
        if (t != 0) single_buffer(kk[c].in[t]);
        connect<>(in1[3*c+t], kk[c].in[t]);
        dimensions(kk[c].in[t]) = {ConfigT::QKV_COLS};
      }
      // A single 144-byte buffer uses another bank beside token 0.
      single_buffer(kk[c].in[3]);
      connect<>(in2[c], kk[c].in[3]);
      dimensions(kk[c].in[3]) = {ConfigT::PROBABILITY_COLS};
      connect<>(kk[c].out[0], out1[c]);
      dimensions(kk[c].out[0]) = {ConfigT::TOKENS * ConfigT::OUTPUT_COLS};
    }
  }
};