#pragma once
#include <adf.h>
#include <vector>
#include "buffer_location.h"
#include "cached_value_product.h"
using namespace adf;
template<typename ConfigT> class cached_value_product_graph : public graph {
public:
 kernel kk[4];
 input_port in1[4];
 input_port in2[4];
 input_port in3[4];
 output_port out1[4];
 void place_graph(int COL_START,int ROW_START) { for(int c=0;c<4;++c) {
 location<kernel>(kk[c])=tile(COL_START,ROW_START+c);
 location<stack>(kk[c])=bank(COL_START,ROW_START+c,AIE4ML_STACK_BANK);
 location<parameter>(kk[c].param[0])=bank(COL_START,ROW_START+c,2);
 pin_buffer(kk[c].in[0],ConfigT::IN1_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 pin_buffer(kk[c].in[1],ConfigT::IN2_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 pin_buffer(kk[c].in[2],ConfigT::IN3_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 pin_buffer(kk[c].out[0],ConfigT::OUT1_BUFFER_LOCATIONS[c],COL_START,ROW_START);
 }}
 cached_value_product_graph() { for(int c=0;c<4;++c) {
 kk[c]=kernel::create_object<cached_value_product_kernel<ConfigT>>(std::vector<int8_t>(ConfigT::STATE_BYTES,0));
 source(kk[c])="cached_value_product.cpp"; runtime<ratio>(kk[c])=1.0;
 connect<>(in1[c],kk[c].in[0]); dimensions(kk[c].in[0])={3072};
 connect<>(in2[c],kk[c].in[1]); dimensions(kk[c].in[1])={48};
 connect<>(in3[c],kk[c].in[2]); dimensions(kk[c].in[2])={4};
 single_buffer(kk[c].in[2]);
 connect<>(kk[c].out[0],out1[c]); dimensions(kk[c].out[0])={1024};
 }}
};
