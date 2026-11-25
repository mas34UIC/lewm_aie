#pragma once

#include <adf.h>
using namespace adf;


template<
  typename Cfg1
>
struct graph_plan {
  template<typename GraphT>
  static void configure(GraphT& self) {

    read_access(self.transform_aie.kk[0].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});

    write_access(self.transform_aie.kk[0].in[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});

    connect<>(self.ifm[0], self.transform_aie.in1[0]);
    connect<>(self.transform_aie.out1[0], self.ofm[0]);

  }
};