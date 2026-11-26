#pragma once

#include <adf.h>
#include "graph_plan.h"

#include "dense_bias_relu_graph.h"

using namespace adf;

template<
  typename Cfg1
>
class top_graph : public graph {
public:

  adf::input_port  ifm [1];
  adf::output_port ofm [6];

  adf::input_port wts1
    [Cfg1::CAS_NUM * Cfg1::CAS_LENGTH];
  adf::input_port bias1
    [Cfg1::CAS_NUM];

private:
  dense_bias_relu_graph<Cfg1>
    transform_aie;


  friend struct graph_plan<
    Cfg1
  >;

public:
  top_graph() {
    graph_plan<
      Cfg1
    >::configure(*this);

    for (int ch = 0; ch < Cfg1::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg1::CAS_LENGTH; ++col) {
        int idx = ch * Cfg1::CAS_LENGTH + col;
        connect<>(
          wts1[idx],
          transform_aie.wts[idx]
        );
      }

      connect<>(
        bias1[ch],
        transform_aie.bias[ch]
      );
    }

    transform_aie.place_graph(
      Cfg1::col_placement,
      Cfg1::row_placement
    );
  }
};