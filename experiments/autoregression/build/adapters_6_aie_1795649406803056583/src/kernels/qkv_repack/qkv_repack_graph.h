#pragma once

#include <adf.h>
#include "buffer_location.h"
#include "parameters.h"
#include "qkv_repack.h"

using namespace adf;

template<typename ConfigT>
class qkv_repack_graph : public graph {
public:
  input_port in1[ConfigT::CAS_NUM];
  output_port out1[ConfigT::CAS_NUM];
  kernel kk[ConfigT::CAS_NUM];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int p = 0; p < ConfigT::CAS_NUM; ++p) {
      adf::location<adf::kernel>(kk[p]) = adf::tile(COL_START, ROW_START + p);
      adf::location<adf::stack>(kk[p]) = adf::bank(COL_START, ROW_START + p, AIE4ML_STACK_BANK);
      pin_buffer(kk[p].in[0], ConfigT::IN1_BUFFER_LOCATIONS[p], COL_START, ROW_START);
      pin_buffer(kk[p].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[p], COL_START, ROW_START);
    }
  }

  qkv_repack_graph()
  {
    for (int p = 0; p < ConfigT::CAS_NUM; ++p) {
      kk[p] = kernel::create_object<qkv_repack_kernel<ConfigT>>();
      source(kk[p]) = "qkv_repack.cpp";
      runtime<ratio>(kk[p]) = 1.0;
      connect<>(in1[p], kk[p].in[0]);
      dimensions(kk[p].in[0]) = {ConfigT::ELEMENTS};
      connect<>(kk[p].out[0], out1[p]);
      dimensions(kk[p].out[0]) = {ConfigT::ELEMENTS};
    }
  }
};