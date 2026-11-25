#include "parameters.h"
#include "top_graph.h"
#include "kernels/rollout_controller/rollout_controller.h"
#if defined(__AIESIM__)
#include <cstdio>
#endif

using namespace adf;

extern "C" {
  #include "weights/weights_transform_aie.h"
  #include "weights/bias_transform_aie.h"
}

template<typename... Ts> struct type_list {};

class dut_graph : public graph {
public:
  kernel controller;
  output_plio observed_input;
  input_plio plio_data[1];

  input_port wts1[L1Cfg::CAS_NUM * L1Cfg::CAS_LENGTH];
  input_port bias1[L1Cfg::CAS_NUM];

  output_plio plio_ofm[1];

  top_graph<L1Cfg> dut;

  dut_graph() {
    controller = kernel::create_object<rollout_controller>();
    source(controller) = "src/kernels/rollout_controller/rollout_controller.cpp";
    runtime<ratio>(controller) = 0.9;
    // Compiler places this extra controller around the predictor's pinned tiles.
    observed_input = output_plio::create("feedback_input", plio_128_bits, "data/feedback_input.txt");
    connect<>(controller.out[0], dut.ifm[0]);
    connect<>(controller.out[0], observed_input.in[0]);

    for (int chain = 0; chain < L1Cfg::CAS_NUM; ++chain) {
      for (int col = 0; col < L1Cfg::CAS_LENGTH; ++col) {
        int idx = chain * L1Cfg::CAS_LENGTH + col;
        connect<>( wts1[idx], dut.wts1[idx]);
      }

      connect<>( bias1[chain], dut.bias1[chain]);
    }

    for (int ch = 0; ch < 1; ++ch) {
      plio_ofm[ch] = output_plio::create(
        "PLIO_ofm_" + std::to_string(ch),
        plio_128_bits,
        "data/y_p" + std::to_string(ch) + ".txt"
      );
      connect<>(dut.ofm[ch], controller.in[0]);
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
    for (int col = 0; col < L1Cfg::CAS_LENGTH; ++col) {
      int idx = ch * L1Cfg::CAS_LENGTH + col;
      dut.update(
        dut.wts1[idx],
        weights_transform_aie[ch][col],
        1024
      );
    }
  }




  for (int ch = 0; ch < L1Cfg::CAS_NUM; ++ch) {
    dut.update(
      dut.bias1[ch],
      bias_transform_aie[ch],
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