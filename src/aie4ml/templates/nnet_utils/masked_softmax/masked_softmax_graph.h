#pragma once
#include <adf.h>
#include <vector>
#include "buffer_location.h"
#include "masked_softmax.h"
using namespace adf;
template<typename ConfigT> class masked_softmax_graph : public graph {
public:
 kernel kk[4];
 input_port in1[4];
 input_port in2[4];
 output_port out1[4];
 void place_graph(int COL_START,int ROW_START) { for(int c=0;c<4;++c) {
 location<kernel>(kk[c])=tile(COL_START,ROW_START+c);
 location<stack>(kk[c])=bank(COL_START,ROW_START+c,AIE4ML_STACK_BANK);
 pin_buffer(kk[c].in[0],ConfigT::IN1_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 pin_buffer(kk[c].in[1],ConfigT::IN2_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 pin_buffer(kk[c].out[0],ConfigT::OUT1_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 }}
 masked_softmax_graph() { for(int c=0;c<4;++c) {
 kk[c]=kernel::create_object<masked_softmax_kernel<ConfigT>>();
 source(kk[c])="masked_softmax.cpp"; runtime<ratio>(kk[c])=1.0;
 connect<>(in1[c],kk[c].in[0]); dimensions(kk[c].in[0])={48};
 connect<>(in2[c],kk[c].in[1]); dimensions(kk[c].in[1])={4};
 single_buffer(kk[c].in[1]);
 connect<>(kk[c].out[0],out1[c]); dimensions(kk[c].out[0])={48};
 }}
};
