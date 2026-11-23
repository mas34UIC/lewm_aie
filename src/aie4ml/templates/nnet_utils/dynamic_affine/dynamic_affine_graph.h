#pragma once
#include <adf.h>
#include "dynamic_affine.h"
#include "buffer_location.h"
#include "parameters.h"

using namespace adf;

// One AIE kernel per row partition. The three inputs use identical physical
// traversal: element i of each port belongs to the same logical element.
template<typename ConfigT>
class dynamic_affine_graph : public graph {
public:
  static constexpr unsigned CAS_NUM = ConfigT::CAS_NUM;
  static constexpr unsigned TILE_ELEMENTS = ConfigT::TILE_ELEMENTS;

  input_port in1[CAS_NUM]; // X
  input_port in2[CAS_NUM]; // G, the dynamic gain
  input_port in3[CAS_NUM]; // B, the dynamic shift
  output_port out1[CAS_NUM];
  kernel kk[CAS_NUM];

  void place_graph(int COL_START, int ROW_START)
  {
    for (int row = 0; row < CAS_NUM; ++row) {
      const int tileCol = COL_START;
      const int tileRow = ROW_START + row;
      adf::location<adf::kernel>(kk[row]) = adf::tile(tileCol, tileRow);
      adf::location<adf::stack>(kk[row]) = adf::bank(tileCol, tileRow, AIE4ML_STACK_BANK);
      pin_buffer(kk[row].in[0], ConfigT::IN1_BUFFER_LOCATIONS[row], COL_START, ROW_START);
      pin_buffer(kk[row].in[1], ConfigT::IN2_BUFFER_LOCATIONS[row], COL_START, ROW_START);
      pin_buffer(kk[row].in[2], ConfigT::IN3_BUFFER_LOCATIONS[row], COL_START, ROW_START);
      pin_buffer(kk[row].out[0], ConfigT::OUT1_BUFFER_LOCATIONS[row], COL_START, ROW_START);
    }
  }

  dynamic_affine_graph()
  {
    for (int row = 0; row < CAS_NUM; ++row) {
      kk[row] = kernel::create_object<dynamic_affine_kernel<ConfigT>>();
      source(kk[row]) = "dynamic_affine.cpp";
      runtime<ratio>(kk[row]) = 1.0;
    }

    for (int row = 0; row < CAS_NUM; ++row) {
      connect<>(in1[row], kk[row].in[0]);
      connect<>(in2[row], kk[row].in[1]);
      connect<>(in3[row], kk[row].in[2]);
      connect<>(kk[row].out[0], out1[row]);
      dimensions(kk[row].in[0]) = {TILE_ELEMENTS};
      dimensions(kk[row].in[1]) = {TILE_ELEMENTS};
      dimensions(kk[row].in[2]) = {TILE_ELEMENTS};
      dimensions(kk[row].out[0]) = {TILE_ELEMENTS};
    }
  }
};