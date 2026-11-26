#pragma once

#include <adf.h>
using namespace adf;


template<
  typename Cfg1,
  typename Cfg2,
  typename Cfg3,
  typename Cfg4,
  typename Cfg5,
  typename Cfg6,
  typename Cfg7,
  typename Cfg8,
  typename Cfg9,
  typename Cfg10,
  typename Cfg11,
  typename Cfg12,
  typename Cfg13,
  typename Cfg14,
  typename Cfg15,
  typename Cfg16,
  typename Cfg17
>
struct graph_plan {
  template<typename GraphT>
  static void configure(GraphT& self) {
    self.buffer_mod_msa_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      1,
      6
    );
    num_buffers(self.buffer_mod_msa_raw) = 2;

    connect<>(self.dynamic_affine_add_mod_msa_aie.out1[0], self.buffer_mod_msa_raw.in[0]);
    write_access(self.buffer_mod_msa_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=24 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_mod_msa_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[0], self.qkv_aie.in1[0]);
    read_access(self.buffer_mod_msa_raw.out[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 32, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[1], self.qkv_aie.in1[1]);
    read_access(self.buffer_mod_msa_raw.out[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 64, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[2], self.qkv_aie.in1[2]);
    read_access(self.buffer_mod_msa_raw.out[3]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 96, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[3], self.qkv_aie.in1[3]);
    read_access(self.buffer_mod_msa_raw.out[4]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 128, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[4], self.qkv_aie.in1[4]);
    read_access(self.buffer_mod_msa_raw.out[5]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 160, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_msa_raw.out[5], self.qkv_aie.in1[5]);
    self.buffer_qkv_raw = adf::shared_buffer<int8_t>::create(
      { 3136, 4 },
      7,
      1
    );
    num_buffers(self.buffer_qkv_raw) = 2;

    connect<>(self.qkv_aie.out1[0], self.buffer_qkv_raw.in[0]);
    write_access(self.buffer_qkv_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[1], self.buffer_qkv_raw.in[1]);
    write_access(self.buffer_qkv_raw.in[1]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 448, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[2], self.buffer_qkv_raw.in[2]);
    write_access(self.buffer_qkv_raw.in[2]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 896, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[3], self.buffer_qkv_raw.in[3]);
    write_access(self.buffer_qkv_raw.in[3]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 1344, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[4], self.buffer_qkv_raw.in[4]);
    write_access(self.buffer_qkv_raw.in[4]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 1792, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[5], self.buffer_qkv_raw.in[5]);
    write_access(self.buffer_qkv_raw.in[5]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 2240, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.qkv_aie.out1[6], self.buffer_qkv_raw.in[6]);
    write_access(self.buffer_qkv_raw.in[6]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 2688, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=56 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_qkv_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 3136, 4 },
  .tiling_dimension = { 3072, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_raw.out[0], self.qkv_repack_aie.in1[0]);
    self.buffer_qkv_repacked = adf::shared_buffer<int8_t>::create(
      { 3072, 4 },
      1,
      4
    );
    num_buffers(self.buffer_qkv_repacked) = 2;

    connect<>(self.qkv_repack_aie.out1[0], self.buffer_qkv_repacked.in[0]);
    write_access(self.buffer_qkv_repacked.in[0]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
});
    read_access(self.buffer_qkv_repacked.out[0]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked.out[0], self.cached_qk_aie.in1[0]);
    read_access(self.buffer_qkv_repacked.out[1]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 1 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked.out[1], self.cached_qk_aie.in1[1]);
    read_access(self.buffer_qkv_repacked.out[2]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 2 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked.out[2], self.cached_qk_aie.in1[2]);
    read_access(self.buffer_qkv_repacked.out[3]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 3 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked.out[3], self.cached_qk_aie.in1[3]);
    self.buffer_qkv_repacked_2 = adf::shared_buffer<int8_t>::create(
      { 3072, 4 },
      1,
      4
    );
    num_buffers(self.buffer_qkv_repacked_2) = 2;

    connect<>(self.qkv_repack_aie.out1[0], self.buffer_qkv_repacked_2.in[0]);
    write_access(self.buffer_qkv_repacked_2.in[0]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
});
    read_access(self.buffer_qkv_repacked_2.out[0]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked_2.out[0], self.cached_value_product_aie.in1[0]);
    read_access(self.buffer_qkv_repacked_2.out[1]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 1 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked_2.out[1], self.cached_value_product_aie.in1[1]);
    read_access(self.buffer_qkv_repacked_2.out[2]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 2 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked_2.out[2], self.cached_value_product_aie.in1[2]);
    read_access(self.buffer_qkv_repacked_2.out[3]) = adf::tiling({
  .buffer_dimension = { 3072, 4 },
  .tiling_dimension = { 3072, 1 },
  .offset           = { 0, 3 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=3072, .wrap=1 }
    }
    , .boundary_dimension = { 3072, 4 }
});
    connect<>(self.buffer_qkv_repacked_2.out[3], self.cached_value_product_aie.in1[3]);
    self.buffer_cached_value_product_raw = adf::shared_buffer<int8_t>::create(
      { 1024, 4 },
      4,
      8
    );
    num_buffers(self.buffer_cached_value_product_raw) = 2;

    connect<>(self.cached_value_product_aie.out1[0], self.buffer_cached_value_product_raw.in[0]);
    write_access(self.buffer_cached_value_product_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 1024, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=1024, .wrap=1 }
    }
});
    connect<>(self.cached_value_product_aie.out1[1], self.buffer_cached_value_product_raw.in[1]);
    write_access(self.buffer_cached_value_product_raw.in[1]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 1024, 1 },
  .offset           = { 0, 1 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=1024, .wrap=1 }
    }
});
    connect<>(self.cached_value_product_aie.out1[2], self.buffer_cached_value_product_raw.in[2]);
    write_access(self.buffer_cached_value_product_raw.in[2]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 1024, 1 },
  .offset           = { 0, 2 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=1024, .wrap=1 }
    }
});
    connect<>(self.cached_value_product_aie.out1[3], self.buffer_cached_value_product_raw.in[3]);
    write_access(self.buffer_cached_value_product_raw.in[3]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 1024, 1 },
  .offset           = { 0, 3 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=1024, .wrap=1 }
    }
});
    read_access(self.buffer_cached_value_product_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[0], self.output_projection_aie.in1[0]);
    read_access(self.buffer_cached_value_product_raw.out[1]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 128, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[1], self.output_projection_aie.in1[1]);
    read_access(self.buffer_cached_value_product_raw.out[2]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 256, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[2], self.output_projection_aie.in1[2]);
    read_access(self.buffer_cached_value_product_raw.out[3]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 384, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[3], self.output_projection_aie.in1[3]);
    read_access(self.buffer_cached_value_product_raw.out[4]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 512, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[4], self.output_projection_aie.in1[4]);
    read_access(self.buffer_cached_value_product_raw.out[5]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 640, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[5], self.output_projection_aie.in1[5]);
    read_access(self.buffer_cached_value_product_raw.out[6]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 768, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[6], self.output_projection_aie.in1[6]);
    read_access(self.buffer_cached_value_product_raw.out[7]) = adf::tiling({
  .buffer_dimension = { 1024, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 896, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=16 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 1024, 4 }
});
    connect<>(self.buffer_cached_value_product_raw.out[7], self.output_projection_aie.in1[7]);
    self.buffer_output_projection_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      3,
      1
    );
    num_buffers(self.buffer_output_projection_raw) = 2;

    connect<>(self.output_projection_aie.out1[0], self.buffer_output_projection_raw.in[0]);
    write_access(self.buffer_output_projection_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=8 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.output_projection_aie.out1[1], self.buffer_output_projection_raw.in[1]);
    write_access(self.buffer_output_projection_raw.in[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 64, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=8 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.output_projection_aie.out1[2], self.buffer_output_projection_raw.in[2]);
    write_access(self.buffer_output_projection_raw.in[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 128, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=8 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_output_projection_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_output_projection_raw.out[0], self.dynamic_affine_add_residual_msa_aie.in1[0]);
    self.buffer_residual_msa_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      1,
      1
    );
    num_buffers(self.buffer_residual_msa_raw) = 2;

    connect<>(self.dynamic_affine_add_residual_msa_aie.out1[0], self.buffer_residual_msa_raw.in[0]);
    write_access(self.buffer_residual_msa_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
});
    read_access(self.buffer_residual_msa_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=24 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_residual_msa_raw.out[0], self.norm2_aie.in1[0]);
    self.buffer_mod_mlp_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      1,
      4
    );
    num_buffers(self.buffer_mod_mlp_raw) = 2;

    connect<>(self.dynamic_affine_add_mod_mlp_aie.out1[0], self.buffer_mod_mlp_raw.in[0]);
    write_access(self.buffer_mod_mlp_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=24 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_mod_mlp_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_mlp_raw.out[0], self.mlp_fc1_aie.in1[0]);
    read_access(self.buffer_mod_mlp_raw.out[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 48, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_mlp_raw.out[1], self.mlp_fc1_aie.in1[1]);
    read_access(self.buffer_mod_mlp_raw.out[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 96, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_mlp_raw.out[2], self.mlp_fc1_aie.in1[2]);
    read_access(self.buffer_mod_mlp_raw.out[3]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 144, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mod_mlp_raw.out[3], self.mlp_fc1_aie.in1[3]);
    self.buffer_mlp_fc2_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      4,
      1
    );
    num_buffers(self.buffer_mlp_fc2_raw) = 2;

    connect<>(self.mlp_fc2_aie.out1[0], self.buffer_mlp_fc2_raw.in[0]);
    write_access(self.buffer_mlp_fc2_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.mlp_fc2_aie.out1[1], self.buffer_mlp_fc2_raw.in[1]);
    write_access(self.buffer_mlp_fc2_raw.in[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 48, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.mlp_fc2_aie.out1[2], self.buffer_mlp_fc2_raw.in[2]);
    write_access(self.buffer_mlp_fc2_raw.in[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 96, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    connect<>(self.mlp_fc2_aie.out1[3], self.buffer_mlp_fc2_raw.in[3]);
    write_access(self.buffer_mlp_fc2_raw.in[3]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 144, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=6 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_mlp_fc2_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_mlp_fc2_raw.out[0], self.dynamic_affine_add_residual_mlp_aie.in1[0]);
    self.buffer_residual_mlp_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      1,
      1
    );
    num_buffers(self.buffer_residual_mlp_raw) = 2;

    connect<>(self.dynamic_affine_add_residual_mlp_aie.out1[0], self.buffer_residual_mlp_raw.in[0]);
    write_access(self.buffer_residual_mlp_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
});
    read_access(self.buffer_residual_mlp_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=24 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_residual_mlp_raw.out[0], self.predictor_output_norm_aie.in1[0]);
    self.buffer_predictor_output_norm_raw = adf::shared_buffer<int8_t>::create(
      { 192, 4 },
      1,
      6
    );
    num_buffers(self.buffer_predictor_output_norm_raw) = 2;

    connect<>(self.predictor_output_norm_aie.out1[0], self.buffer_predictor_output_norm_raw.in[0]);
    write_access(self.buffer_predictor_output_norm_raw.in[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=24 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
});
    read_access(self.buffer_predictor_output_norm_raw.out[0]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[0], self.predictor_output_fc1_aie.in1[0]);
    read_access(self.buffer_predictor_output_norm_raw.out[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 32, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[1], self.predictor_output_fc1_aie.in1[1]);
    read_access(self.buffer_predictor_output_norm_raw.out[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 64, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[2], self.predictor_output_fc1_aie.in1[2]);
    read_access(self.buffer_predictor_output_norm_raw.out[3]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 96, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[3], self.predictor_output_fc1_aie.in1[3]);
    read_access(self.buffer_predictor_output_norm_raw.out[4]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 128, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[4], self.predictor_output_fc1_aie.in1[4]);
    read_access(self.buffer_predictor_output_norm_raw.out[5]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 8, 4 },
  .offset           = { 160, 0 }
    , .tile_traversal = {
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=1, .stride=4, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    connect<>(self.buffer_predictor_output_norm_raw.out[5], self.predictor_output_fc1_aie.in1[5]);

    read_access(self.predictor_output_fc2_aie.kk[3].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    read_access(self.predictor_output_fc2_aie.kk[7].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    read_access(self.predictor_output_fc2_aie.kk[11].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    read_access(self.predictor_output_fc2_aie.kk[15].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    read_access(self.predictor_output_fc2_aie.kk[19].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    read_access(self.predictor_output_fc2_aie.kk[23].out[0]) = adf::tiling({
  .buffer_dimension = { 32, 4, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=4 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});

    write_access(self.norm1_aie.kk[0].in[0]) = adf::tiling({
  .buffer_dimension = { 32, 24, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=24 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    write_access(self.dynamic_affine_add_mod_msa_aie.kk[0].in[1]) = adf::tiling({
  .buffer_dimension = { 32, 24, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=24 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    write_access(self.dynamic_affine_add_mod_msa_aie.kk[0].in[2]) = adf::tiling({
  .buffer_dimension = { 32, 24, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=24 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    write_access(self.cached_qk_aie.kk[0].in[1]) = adf::tiling({
  .buffer_dimension = { 2, 1 },
  .tiling_dimension = { 2, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=2, .wrap=1 }
    }
    , .boundary_dimension = { 2, 1 }
});
    write_access(self.cached_qk_aie.kk[1].in[1]) = adf::tiling({
  .buffer_dimension = { 2, 1 },
  .tiling_dimension = { 2, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=2, .wrap=1 }
    }
    , .boundary_dimension = { 2, 1 }
});
    write_access(self.cached_qk_aie.kk[2].in[1]) = adf::tiling({
  .buffer_dimension = { 2, 1 },
  .tiling_dimension = { 2, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=2, .wrap=1 }
    }
    , .boundary_dimension = { 2, 1 }
});
    write_access(self.cached_qk_aie.kk[3].in[1]) = adf::tiling({
  .buffer_dimension = { 2, 1 },
  .tiling_dimension = { 2, 1 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=1 },
{ .dimension=0, .stride=2, .wrap=1 }
    }
    , .boundary_dimension = { 2, 1 }
});
    write_access(self.dynamic_affine_add_residual_msa_aie.kk[0].in[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    write_access(self.dynamic_affine_add_residual_msa_aie.kk[0].in[2]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});
    write_access(self.dynamic_affine_add_mod_mlp_aie.kk[0].in[1]) = adf::tiling({
  .buffer_dimension = { 32, 24, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=24 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    write_access(self.dynamic_affine_add_mod_mlp_aie.kk[0].in[2]) = adf::tiling({
  .buffer_dimension = { 32, 24, 1 },
  .tiling_dimension = { 8, 1, 1 },
  .offset           = { 0, 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=1, .wrap=24 },
{ .dimension=0, .stride=8, .wrap=4 },
{ .dimension=2, .stride=1, .wrap=1 }
    }
});
    write_access(self.dynamic_affine_add_residual_mlp_aie.kk[0].in[1]) = adf::tiling({
  .buffer_dimension = { 192, 4 },
  .tiling_dimension = { 192, 4 },
  .offset           = { 0, 0 }
    , .tile_traversal = {
{ .dimension=1, .stride=4, .wrap=1 },
{ .dimension=0, .stride=192, .wrap=1 }
    }
    , .boundary_dimension = { 192, 4 }
});

    connect<>(self.ifm[0], self.norm1_aie.in1[0]);
    connect<>(self.norm1_aie.out1[0], self.dynamic_affine_add_mod_msa_aie.in1[0]);
    connect<>(self.ifm[1], self.dynamic_affine_add_mod_msa_aie.in2[0]);
    connect<>(self.ifm[2], self.dynamic_affine_add_mod_msa_aie.in3[0]);
    connect<>(self.ifm[3], self.cached_qk_aie.in2[0]);
    connect<>(self.ifm[4], self.cached_qk_aie.in2[1]);
    connect<>(self.ifm[5], self.cached_qk_aie.in2[2]);
    connect<>(self.ifm[6], self.cached_qk_aie.in2[3]);
    connect<>(self.cached_qk_aie.out1[0], self.masked_softmax_aie.in1[0]);
    connect<>(self.cached_qk_aie.out1[1], self.masked_softmax_aie.in1[1]);
    connect<>(self.cached_qk_aie.out1[2], self.masked_softmax_aie.in1[2]);
    connect<>(self.cached_qk_aie.out1[3], self.masked_softmax_aie.in1[3]);
    connect<>(self.cached_qk_aie.out2[0], self.masked_softmax_aie.in2[0]);
    connect<>(self.cached_qk_aie.out2[1], self.masked_softmax_aie.in2[1]);
    connect<>(self.cached_qk_aie.out2[2], self.masked_softmax_aie.in2[2]);
    connect<>(self.cached_qk_aie.out2[3], self.masked_softmax_aie.in2[3]);
    connect<>(self.masked_softmax_aie.out1[0], self.cached_value_product_aie.in2[0]);
    connect<>(self.masked_softmax_aie.out1[1], self.cached_value_product_aie.in2[1]);
    connect<>(self.masked_softmax_aie.out1[2], self.cached_value_product_aie.in2[2]);
    connect<>(self.masked_softmax_aie.out1[3], self.cached_value_product_aie.in2[3]);
    connect<>(self.cached_qk_aie.out2[0], self.cached_value_product_aie.in3[0]);
    connect<>(self.cached_qk_aie.out2[1], self.cached_value_product_aie.in3[1]);
    connect<>(self.cached_qk_aie.out2[2], self.cached_value_product_aie.in3[2]);
    connect<>(self.cached_qk_aie.out2[3], self.cached_value_product_aie.in3[3]);
    connect<>(self.ifm[7], self.dynamic_affine_add_residual_msa_aie.in2[0]);
    connect<>(self.ifm[8], self.dynamic_affine_add_residual_msa_aie.in3[0]);
    connect<>(self.norm2_aie.out1[0], self.dynamic_affine_add_mod_mlp_aie.in1[0]);
    connect<>(self.ifm[9], self.dynamic_affine_add_mod_mlp_aie.in2[0]);
    connect<>(self.ifm[10], self.dynamic_affine_add_mod_mlp_aie.in3[0]);
    connect<>(self.mlp_fc1_aie.out1[0], self.mlp_fc2_aie.in1[0]);
    connect<>(self.mlp_fc1_aie.out1[1], self.mlp_fc2_aie.in1[1]);
    connect<>(self.mlp_fc1_aie.out1[2], self.mlp_fc2_aie.in1[2]);
    connect<>(self.mlp_fc1_aie.out1[3], self.mlp_fc2_aie.in1[3]);
    connect<>(self.mlp_fc1_aie.out1[4], self.mlp_fc2_aie.in1[4]);
    connect<>(self.mlp_fc1_aie.out1[5], self.mlp_fc2_aie.in1[5]);
    connect<>(self.mlp_fc1_aie.out1[6], self.mlp_fc2_aie.in1[6]);
    connect<>(self.mlp_fc1_aie.out1[7], self.mlp_fc2_aie.in1[7]);
    connect<>(self.ifm[11], self.dynamic_affine_add_residual_mlp_aie.in2[0]);
    connect<>(self.dynamic_affine_add_residual_msa_aie.out1[0], self.dynamic_affine_add_residual_mlp_aie.in3[0]);
    connect<>(self.predictor_output_fc1_aie.out1[0], self.predictor_output_fc2_aie.in1[0]);
    connect<>(self.predictor_output_fc1_aie.out1[1], self.predictor_output_fc2_aie.in1[1]);
    connect<>(self.predictor_output_fc1_aie.out1[2], self.predictor_output_fc2_aie.in1[2]);
    connect<>(self.predictor_output_fc1_aie.out1[3], self.predictor_output_fc2_aie.in1[3]);
    connect<>(self.predictor_output_fc2_aie.out1[0], self.ofm[0]);
    connect<>(self.predictor_output_fc2_aie.out1[1], self.ofm[1]);
    connect<>(self.predictor_output_fc2_aie.out1[2], self.ofm[2]);
    connect<>(self.predictor_output_fc2_aie.out1[3], self.ofm[3]);
    connect<>(self.predictor_output_fc2_aie.out1[4], self.ofm[4]);
    connect<>(self.predictor_output_fc2_aie.out1[5], self.ofm[5]);

  }
};