#pragma once

#include <adf.h>
#include "graph_plan.h"

#include "layer_norm_graph.h"
#include "dynamic_affine_graph.h"
#include "dense_bias_relu_graph.h"
#include "qkv_repack_graph.h"
#include "cached_qk_graph.h"
#include "masked_softmax_graph.h"
#include "cached_value_product_graph.h"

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
class top_graph : public graph {
public:

  adf::input_port  ifm [12];
  adf::output_port ofm [6];

  adf::input_port gamma1
    [Cfg1::CAS_NUM];
  adf::input_port beta1
    [Cfg1::CAS_NUM];
  adf::input_port wts3
    [Cfg3::CAS_NUM * Cfg3::CAS_LENGTH];
  adf::input_port bias3
    [Cfg3::CAS_NUM];
  adf::input_port wts8
    [Cfg8::CAS_NUM * Cfg8::CAS_LENGTH];
  adf::input_port bias8
    [Cfg8::CAS_NUM];
  adf::input_port gamma10
    [Cfg10::CAS_NUM];
  adf::input_port beta10
    [Cfg10::CAS_NUM];
  adf::input_port wts12
    [Cfg12::CAS_NUM * Cfg12::CAS_LENGTH];
  adf::input_port bias12
    [Cfg12::CAS_NUM];
  adf::input_port wts13
    [Cfg13::CAS_NUM * Cfg13::CAS_LENGTH];
  adf::input_port bias13
    [Cfg13::CAS_NUM];
  adf::input_port gamma15
    [Cfg15::CAS_NUM];
  adf::input_port beta15
    [Cfg15::CAS_NUM];
  adf::input_port wts16
    [Cfg16::CAS_NUM * Cfg16::CAS_LENGTH];
  adf::input_port bias16
    [Cfg16::CAS_NUM];
  adf::input_port wts17
    [Cfg17::CAS_NUM * Cfg17::CAS_LENGTH];
  adf::input_port bias17
    [Cfg17::CAS_NUM];

private:
  layer_norm_graph<Cfg1>
    norm1_aie;
  dynamic_affine_graph<Cfg2>
    dynamic_affine_add_mod_msa_aie;
  dense_bias_relu_graph<Cfg3>
    qkv_aie;
  qkv_repack_graph<Cfg4>
    qkv_repack_aie;
  cached_qk_graph<Cfg5>
    cached_qk_aie;
  masked_softmax_graph<Cfg6>
    masked_softmax_aie;
  cached_value_product_graph<Cfg7>
    cached_value_product_aie;
  dense_bias_relu_graph<Cfg8>
    output_projection_aie;
  dynamic_affine_graph<Cfg9>
    dynamic_affine_add_residual_msa_aie;
  layer_norm_graph<Cfg10>
    norm2_aie;
  dynamic_affine_graph<Cfg11>
    dynamic_affine_add_mod_mlp_aie;
  dense_bias_relu_graph<Cfg12>
    mlp_fc1_aie;
  dense_bias_relu_graph<Cfg13>
    mlp_fc2_aie;
  dynamic_affine_graph<Cfg14>
    dynamic_affine_add_residual_mlp_aie;
  layer_norm_graph<Cfg15>
    predictor_output_norm_aie;
  dense_bias_relu_graph<Cfg16>
    predictor_output_fc1_aie;
  dense_bias_relu_graph<Cfg17>
    predictor_output_fc2_aie;

  adf::shared_buffer<int8_t> buffer_mod_msa_raw;
  adf::shared_buffer<int8_t> buffer_qkv_raw;
  adf::shared_buffer<int8_t> buffer_qkv_repacked;
  adf::shared_buffer<int8_t> buffer_qkv_repacked_2;
  adf::shared_buffer<int8_t> buffer_cached_value_product_raw;
  adf::shared_buffer<int8_t> buffer_output_projection_raw;
  adf::shared_buffer<int8_t> buffer_residual_msa_raw;
  adf::shared_buffer<int8_t> buffer_mod_mlp_raw;
  adf::shared_buffer<int8_t> buffer_mlp_fc2_raw;
  adf::shared_buffer<int8_t> buffer_residual_mlp_raw;
  adf::shared_buffer<int8_t> buffer_predictor_output_norm_raw;

  friend struct graph_plan<
    Cfg1,
    Cfg2,
    Cfg3,
    Cfg4,
    Cfg5,
    Cfg6,
    Cfg7,
    Cfg8,
    Cfg9,
    Cfg10,
    Cfg11,
    Cfg12,
    Cfg13,
    Cfg14,
    Cfg15,
    Cfg16,
    Cfg17
  >;

public:
  top_graph() {
    graph_plan<
      Cfg1,
      Cfg2,
      Cfg3,
      Cfg4,
      Cfg5,
      Cfg6,
      Cfg7,
      Cfg8,
      Cfg9,
      Cfg10,
      Cfg11,
      Cfg12,
      Cfg13,
      Cfg14,
      Cfg15,
      Cfg16,
      Cfg17
    >::configure(*this);

    for (int ch = 0; ch < Cfg1::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg1::CAS_LENGTH; ++col) {
        int idx = ch * Cfg1::CAS_LENGTH + col;
      }

      connect<>(
        gamma1[ch],
        norm1_aie.gamma[ch]
      );
      connect<>(
        beta1[ch],
        norm1_aie.beta[ch]
      );
    }
    for (int ch = 0; ch < Cfg2::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg2::CAS_LENGTH; ++col) {
        int idx = ch * Cfg2::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg3::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg3::CAS_LENGTH; ++col) {
        int idx = ch * Cfg3::CAS_LENGTH + col;
        connect<>(
          wts3[idx],
          qkv_aie.wts[idx]
        );
      }

      connect<>(
        bias3[ch],
        qkv_aie.bias[ch]
      );
    }
    for (int ch = 0; ch < Cfg4::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg4::CAS_LENGTH; ++col) {
        int idx = ch * Cfg4::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg5::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg5::CAS_LENGTH; ++col) {
        int idx = ch * Cfg5::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg6::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg6::CAS_LENGTH; ++col) {
        int idx = ch * Cfg6::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg7::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg7::CAS_LENGTH; ++col) {
        int idx = ch * Cfg7::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg8::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg8::CAS_LENGTH; ++col) {
        int idx = ch * Cfg8::CAS_LENGTH + col;
        connect<>(
          wts8[idx],
          output_projection_aie.wts[idx]
        );
      }

      connect<>(
        bias8[ch],
        output_projection_aie.bias[ch]
      );
    }
    for (int ch = 0; ch < Cfg9::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg9::CAS_LENGTH; ++col) {
        int idx = ch * Cfg9::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg10::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg10::CAS_LENGTH; ++col) {
        int idx = ch * Cfg10::CAS_LENGTH + col;
      }

      connect<>(
        gamma10[ch],
        norm2_aie.gamma[ch]
      );
      connect<>(
        beta10[ch],
        norm2_aie.beta[ch]
      );
    }
    for (int ch = 0; ch < Cfg11::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg11::CAS_LENGTH; ++col) {
        int idx = ch * Cfg11::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg12::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg12::CAS_LENGTH; ++col) {
        int idx = ch * Cfg12::CAS_LENGTH + col;
        connect<>(
          wts12[idx],
          mlp_fc1_aie.wts[idx]
        );
      }

      connect<>(
        bias12[ch],
        mlp_fc1_aie.bias[ch]
      );
    }
    for (int ch = 0; ch < Cfg13::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg13::CAS_LENGTH; ++col) {
        int idx = ch * Cfg13::CAS_LENGTH + col;
        connect<>(
          wts13[idx],
          mlp_fc2_aie.wts[idx]
        );
      }

      connect<>(
        bias13[ch],
        mlp_fc2_aie.bias[ch]
      );
    }
    for (int ch = 0; ch < Cfg14::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg14::CAS_LENGTH; ++col) {
        int idx = ch * Cfg14::CAS_LENGTH + col;
      }

    }
    for (int ch = 0; ch < Cfg15::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg15::CAS_LENGTH; ++col) {
        int idx = ch * Cfg15::CAS_LENGTH + col;
      }

      connect<>(
        gamma15[ch],
        predictor_output_norm_aie.gamma[ch]
      );
      connect<>(
        beta15[ch],
        predictor_output_norm_aie.beta[ch]
      );
    }
    for (int ch = 0; ch < Cfg16::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg16::CAS_LENGTH; ++col) {
        int idx = ch * Cfg16::CAS_LENGTH + col;
        connect<>(
          wts16[idx],
          predictor_output_fc1_aie.wts[idx]
        );
      }

      connect<>(
        bias16[ch],
        predictor_output_fc1_aie.bias[ch]
      );
    }
    for (int ch = 0; ch < Cfg17::CAS_NUM; ++ch) {
      for (int col = 0; col < Cfg17::CAS_LENGTH; ++col) {
        int idx = ch * Cfg17::CAS_LENGTH + col;
        connect<>(
          wts17[idx],
          predictor_output_fc2_aie.wts[idx]
        );
      }

      connect<>(
        bias17[ch],
        predictor_output_fc2_aie.bias[ch]
      );
    }

    norm1_aie.place_graph(
      Cfg1::col_placement,
      Cfg1::row_placement
    );
    dynamic_affine_add_mod_msa_aie.place_graph(
      Cfg2::col_placement,
      Cfg2::row_placement
    );
    qkv_aie.place_graph(
      Cfg3::col_placement,
      Cfg3::row_placement
    );
    qkv_repack_aie.place_graph(
      Cfg4::col_placement,
      Cfg4::row_placement
    );
    cached_qk_aie.place_graph(
      Cfg5::col_placement,
      Cfg5::row_placement
    );
    masked_softmax_aie.place_graph(
      Cfg6::col_placement,
      Cfg6::row_placement
    );
    cached_value_product_aie.place_graph(
      Cfg7::col_placement,
      Cfg7::row_placement
    );
    output_projection_aie.place_graph(
      Cfg8::col_placement,
      Cfg8::row_placement
    );
    dynamic_affine_add_residual_msa_aie.place_graph(
      Cfg9::col_placement,
      Cfg9::row_placement
    );
    norm2_aie.place_graph(
      Cfg10::col_placement,
      Cfg10::row_placement
    );
    dynamic_affine_add_mod_mlp_aie.place_graph(
      Cfg11::col_placement,
      Cfg11::row_placement
    );
    mlp_fc1_aie.place_graph(
      Cfg12::col_placement,
      Cfg12::row_placement
    );
    mlp_fc2_aie.place_graph(
      Cfg13::col_placement,
      Cfg13::row_placement
    );
    dynamic_affine_add_residual_mlp_aie.place_graph(
      Cfg14::col_placement,
      Cfg14::row_placement
    );
    predictor_output_norm_aie.place_graph(
      Cfg15::col_placement,
      Cfg15::row_placement
    );
    predictor_output_fc1_aie.place_graph(
      Cfg16::col_placement,
      Cfg16::row_placement
    );
    predictor_output_fc2_aie.place_graph(
      Cfg17::col_placement,
      Cfg17::row_placement
    );
  }
};