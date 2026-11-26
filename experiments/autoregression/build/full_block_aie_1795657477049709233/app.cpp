#include "parameters.h"
#include "top_graph.h"
#include "kernels/rollout_controller/rollout_controller.h"
#include "kernels/rollout_adapters/rollout_adapters.h"
#if defined(__AIESIM__)
#include <cstdio>
#endif

using namespace adf;

extern "C" {
  #include "weights/gamma_norm1_aie.h"
  #include "weights/beta_norm1_aie.h"
  #include "weights/weights_qkv_aie.h"
  #include "weights/bias_qkv_aie.h"
  #include "weights/weights_output_projection_aie.h"
  #include "weights/bias_output_projection_aie.h"
  #include "weights/gamma_norm2_aie.h"
  #include "weights/beta_norm2_aie.h"
  #include "weights/weights_mlp_fc1_aie.h"
  #include "weights/bias_mlp_fc1_aie.h"
  #include "weights/weights_mlp_fc2_aie.h"
  #include "weights/bias_mlp_fc2_aie.h"
  #include "weights/gamma_predictor_output_norm_aie.h"
  #include "weights/beta_predictor_output_norm_aie.h"
  #include "weights/weights_predictor_output_fc1_aie.h"
  #include "weights/bias_predictor_output_fc1_aie.h"
  #include "weights/weights_predictor_output_fc2_aie.h"
  #include "weights/bias_predictor_output_fc2_aie.h"
}

template<typename... Ts> struct type_list {};

class dut_graph : public graph {
public:
  kernel controller;
  kernel scatter[2];
  kernel gather;
  output_plio observed_input;
  input_plio plio_data[12];

  input_port gamma1[L1Cfg::CAS_NUM];
  input_port beta1[L1Cfg::CAS_NUM];
  input_port wts3[L3Cfg::CAS_NUM * L3Cfg::CAS_LENGTH];
  input_port bias3[L3Cfg::CAS_NUM];
  input_port wts8[L8Cfg::CAS_NUM * L8Cfg::CAS_LENGTH];
  input_port bias8[L8Cfg::CAS_NUM];
  input_port gamma10[L10Cfg::CAS_NUM];
  input_port beta10[L10Cfg::CAS_NUM];
  input_port wts12[L12Cfg::CAS_NUM * L12Cfg::CAS_LENGTH];
  input_port bias12[L12Cfg::CAS_NUM];
  input_port wts13[L13Cfg::CAS_NUM * L13Cfg::CAS_LENGTH];
  input_port bias13[L13Cfg::CAS_NUM];
  input_port gamma15[L15Cfg::CAS_NUM];
  input_port beta15[L15Cfg::CAS_NUM];
  input_port wts16[L16Cfg::CAS_NUM * L16Cfg::CAS_LENGTH];
  input_port bias16[L16Cfg::CAS_NUM];
  input_port wts17[L17Cfg::CAS_NUM * L17Cfg::CAS_LENGTH];
  input_port bias17[L17Cfg::CAS_NUM];

  output_plio plio_ofm[6];

  top_graph<L1Cfg, L2Cfg, L3Cfg, L4Cfg, L5Cfg, L6Cfg, L7Cfg, L8Cfg, L9Cfg, L10Cfg, L11Cfg, L12Cfg, L13Cfg, L14Cfg, L15Cfg, L16Cfg, L17Cfg> dut;

  dut_graph() {
    controller = kernel::create_object<rollout_controller>();
    source(controller) = "src/kernels/rollout_controller/rollout_controller.cpp";
    runtime<ratio>(controller) = 0.9;
    // Compiler places this extra controller around the predictor's pinned tiles.
    observed_input = output_plio::create("feedback_input", plio_128_bits, "data/feedback_input.txt");
    scatter[0] = kernel::create_object<rollout_scatter_0>();
    source(scatter[0]) = "src/kernels/rollout_adapters/rollout_adapters.cpp";
    runtime<ratio>(scatter[0]) = 0.9;
    connect<>(controller.out[0], scatter[0].in[0]);
    dimensions(scatter[0].in[0]) = { 768 };
    connect<>(scatter[0].out[0], dut.ifm[0]);
    scatter[1] = kernel::create_object<rollout_scatter_1>();
    source(scatter[1]) = "src/kernels/rollout_adapters/rollout_adapters.cpp";
    runtime<ratio>(scatter[1]) = 0.9;
    connect<>(controller.out[0], scatter[1].in[0]);
    dimensions(scatter[1].in[0]) = { 768 };
    connect<>(scatter[1].out[0], dut.ifm[8]);
    gather = kernel::create_object<rollout_gather>();
    source(gather) = "src/kernels/rollout_adapters/rollout_adapters.cpp";
    runtime<ratio>(gather) = 0.9;
    stack_size(gather) = 4096;
    connect<>(dut.ofm[0], gather.in[0]);
    dimensions(gather.in[0]) = { 128 };
    connect<>(dut.ofm[1], gather.in[1]);
    dimensions(gather.in[1]) = { 128 };
    connect<>(dut.ofm[2], gather.in[2]);
    dimensions(gather.in[2]) = { 128 };
    connect<>(dut.ofm[3], gather.in[3]);
    dimensions(gather.in[3]) = { 128 };
    connect<>(dut.ofm[4], gather.in[4]);
    dimensions(gather.in[4]) = { 128 };
    connect<>(dut.ofm[5], gather.in[5]);
    dimensions(gather.in[5]) = { 128 };
    connect<>(gather.out[0], controller.in[0]);
    plio_data[1] = input_plio::create("PLIO_ifm_1", plio_128_bits, "data/ifm_c1.txt");
    connect<>(plio_data[1].out[0], dut.ifm[1]);
    plio_data[2] = input_plio::create("PLIO_ifm_2", plio_128_bits, "data/ifm_c2.txt");
    connect<>(plio_data[2].out[0], dut.ifm[2]);
    plio_data[3] = input_plio::create("PLIO_ifm_3", plio_128_bits, "data/ifm_c3.txt");
    connect<>(plio_data[3].out[0], dut.ifm[3]);
    plio_data[4] = input_plio::create("PLIO_ifm_4", plio_128_bits, "data/ifm_c4.txt");
    connect<>(plio_data[4].out[0], dut.ifm[4]);
    plio_data[5] = input_plio::create("PLIO_ifm_5", plio_128_bits, "data/ifm_c5.txt");
    connect<>(plio_data[5].out[0], dut.ifm[5]);
    plio_data[6] = input_plio::create("PLIO_ifm_6", plio_128_bits, "data/ifm_c6.txt");
    connect<>(plio_data[6].out[0], dut.ifm[6]);
    plio_data[7] = input_plio::create("PLIO_ifm_7", plio_128_bits, "data/ifm_c7.txt");
    connect<>(plio_data[7].out[0], dut.ifm[7]);
    plio_data[9] = input_plio::create("PLIO_ifm_9", plio_128_bits, "data/ifm_c9.txt");
    connect<>(plio_data[9].out[0], dut.ifm[9]);
    plio_data[10] = input_plio::create("PLIO_ifm_10", plio_128_bits, "data/ifm_c10.txt");
    connect<>(plio_data[10].out[0], dut.ifm[10]);
    plio_data[11] = input_plio::create("PLIO_ifm_11", plio_128_bits, "data/ifm_c11.txt");
    connect<>(plio_data[11].out[0], dut.ifm[11]);
    connect<>(controller.out[0], observed_input.in[0]);

    for (int chain = 0; chain < L1Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L1Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L1Cfg::CAS_LENGTH + col;
      }

      connect<>( gamma1[chain], dut.gamma1[chain]);
      connect<>( beta1[chain], dut.beta1[chain]);
    }
    for (int chain = 0; chain < L2Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L2Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L2Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L3Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L3Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L3Cfg::CAS_LENGTH + col;
        connect<>( wts3[idx], dut.wts3[idx]);
      }

      connect<>( bias3[chain], dut.bias3[chain]);
    }
    for (int chain = 0; chain < L4Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L4Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L4Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L5Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L5Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L5Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L6Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L6Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L6Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L7Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L7Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L7Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L8Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L8Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L8Cfg::CAS_LENGTH + col;
        connect<>( wts8[idx], dut.wts8[idx]);
      }

      connect<>( bias8[chain], dut.bias8[chain]);
    }
    for (int chain = 0; chain < L9Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L9Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L9Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L10Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L10Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L10Cfg::CAS_LENGTH + col;
      }

      connect<>( gamma10[chain], dut.gamma10[chain]);
      connect<>( beta10[chain], dut.beta10[chain]);
    }
    for (int chain = 0; chain < L11Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L11Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L11Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L12Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L12Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L12Cfg::CAS_LENGTH + col;
        connect<>( wts12[idx], dut.wts12[idx]);
      }

      connect<>( bias12[chain], dut.bias12[chain]);
    }
    for (int chain = 0; chain < L13Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L13Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L13Cfg::CAS_LENGTH + col;
        connect<>( wts13[idx], dut.wts13[idx]);
      }

      connect<>( bias13[chain], dut.bias13[chain]);
    }
    for (int chain = 0; chain < L14Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L14Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L14Cfg::CAS_LENGTH + col;
      }

    }
    for (int chain = 0; chain < L15Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L15Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L15Cfg::CAS_LENGTH + col;
      }

      connect<>( gamma15[chain], dut.gamma15[chain]);
      connect<>( beta15[chain], dut.beta15[chain]);
    }
    for (int chain = 0; chain < L16Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L16Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L16Cfg::CAS_LENGTH + col;
        connect<>( wts16[idx], dut.wts16[idx]);
      }

      connect<>( bias16[chain], dut.bias16[chain]);
    }
    for (int chain = 0; chain < L17Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L17Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L17Cfg::CAS_LENGTH + col;
        connect<>( wts17[idx], dut.wts17[idx]);
      }

      connect<>( bias17[chain], dut.bias17[chain]);
    }

    for (int ch = 0; ch < 6; ++ch) {
      plio_ofm[ch] = output_plio::create(
        "PLIO_ofm_" + std::to_string(ch),
        plio_128_bits,
        "data/y_p" + std::to_string(ch) + ".txt"
      );
      connect<>(dut.ofm[ch], plio_ofm[ch].in[0]);
    }
  }
};

dut_graph dut;

#if defined(__AIESIM__) || defined(__X86SIM__)
// Graph iterations the simulator runs.
#define N_ITER 10

int main() {
  dut.init();



  for (int ch = 0; ch < L1Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.gamma1[ch],
      gamma_norm1_aie[ch],
      768
    );
  }



  for (int ch = 0; ch < L1Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.beta1[ch],
      beta_norm1_aie[ch],
      768
    );
  }


  for (int ch = 0; ch < L3Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L3Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L3Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts3[idx],
        weights_qkv_aie[ch][col],
        14336
      );
    }
  }




  for (int ch = 0; ch < L3Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias3[ch],
      bias_qkv_aie[ch],
      448
    );
  }


  for (int ch = 0; ch < L8Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L8Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L8Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts8[idx],
        weights_output_projection_aie[ch][col],
        8192
      );
    }
  }




  for (int ch = 0; ch < L8Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias8[ch],
      bias_output_projection_aie[ch],
      64
    );
  }



  for (int ch = 0; ch < L10Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.gamma10[ch],
      gamma_norm2_aie[ch],
      768
    );
  }



  for (int ch = 0; ch < L10Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.beta10[ch],
      beta_norm2_aie[ch],
      768
    );
  }


  for (int ch = 0; ch < L12Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L12Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L12Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts12[idx],
        weights_mlp_fc1_aie[ch][col],
        12288
      );
    }
  }




  for (int ch = 0; ch < L12Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias12[ch],
      bias_mlp_fc1_aie[ch],
      256
    );
  }


  for (int ch = 0; ch < L13Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L13Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L13Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts13[idx],
        weights_mlp_fc2_aie[ch][col],
        12288
      );
    }
  }




  for (int ch = 0; ch < L13Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias13[ch],
      bias_mlp_fc2_aie[ch],
      48
    );
  }



  for (int ch = 0; ch < L15Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.gamma15[ch],
      gamma_predictor_output_norm_aie[ch],
      768
    );
  }



  for (int ch = 0; ch < L15Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.beta15[ch],
      beta_predictor_output_norm_aie[ch],
      768
    );
  }


  for (int ch = 0; ch < L16Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L16Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L16Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts16[idx],
        weights_predictor_output_fc1_aie[ch][col],
        16384
      );
    }
  }




  for (int ch = 0; ch < L16Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias16[ch],
      bias_predictor_output_fc1_aie[ch],
      512
    );
  }


  for (int ch = 0; ch < L17Cfg::CAS_NUM; ++ch) {
    for (int col = 0; col < L17Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L17Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts17[idx],
        weights_predictor_output_fc2_aie[ch][col],
        16384
      );
    }
  }




  for (int ch = 0; ch < L17Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias17[ch],
      bias_predictor_output_fc2_aie[ch],
      32
    );
  }


#if defined(__AIESIM__)
  dut.run(N_ITER);
  dut.wait();
#else
  dut.run(N_ITER);
#endif
  dut.end();
  return 0;
}
#endif