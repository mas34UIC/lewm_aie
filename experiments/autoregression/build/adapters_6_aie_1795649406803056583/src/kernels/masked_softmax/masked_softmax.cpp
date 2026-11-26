#include "masked_softmax.h"
#include <cassert>
#include "../attention_common/softmax.h"
template<typename ConfigT>
void masked_softmax_kernel<ConfigT>::run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1) {
 const int valid=in2.data()[3]; assert(valid>=1 && valid<=3); if(valid<1 || valid>3) return;
 for(int h=0;h<16;++h) {
   lewm_softmax_row(in1.data()+h*3,out1.data()+h*3,valid,ConfigT::EXP_LUT);
   for(int k=valid;k<3;++k) out1.data()[h*3+k]=0;
 }
}
