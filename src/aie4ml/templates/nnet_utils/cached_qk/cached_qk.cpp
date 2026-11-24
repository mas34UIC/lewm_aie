#include "cached_qk.h"
#include <cassert>
#include "../attention_common/softmax.h"
template<typename ConfigT>
void cached_qk_kernel<ConfigT>::run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1, output_buffer<typename ConfigT::out2_t>& out2) {
 const int group=in2.data()[0], reset=in2.data()[1];
 assert(group>=0 && group<2 && (reset==0 || reset==1));
 if(group<0 || group>=2 || (reset!=0 && reset!=1)) return;
 if(reset) { length[group]=0; active[group]=true; }
 assert(active[group]); if(!active[group]) return;
 const int old=length[group];
 auto* descriptor=out2.data(); descriptor[0]=group;descriptor[1]=reset;descriptor[2]=old;descriptor[3]=old+1;
 const int8_t* src=in1.data(); int8_t* cache=state+group*2048;
 for(int h=0;h<16;++h) {
   const auto q=aie::load_v<64>(src+h*64);
   for(int k=0;k<=old;++k) {
     const auto key=aie::load_v<64>(k==old?src+1024+h*64:cache+h*128+k*64);
     const aie::accum<acc32,64> products=aie::mul<acc32>(q,key);
     int32_t sum=aie::reduce_add(products.template to_vector<int32_t>(0))+ConfigT::BIAS[h*3+old-k];
     uint32_t mag=sum<0?uint32_t(-sum):uint32_t(sum), code=mag>>7, rem=mag&127;
     if(rem>64 || (rem==64 && (code&1))) ++code;
     int32_t signed_code=sum<0?-int32_t(code):int32_t(code);
     out1.data()[h*3+k]=signed_code<-128?-128:signed_code>127?127:signed_code;
   }
   for(int k=old+1;k<3;++k) out1.data()[h*3+k]=0;
   if(old==2) aie::store_v(cache+h*128,aie::load_v<64>(cache+h*128+64));
   aie::store_v(cache+h*128+(old==0?0:64),aie::load_v<64>(src+1024+h*64));
 }
 length[group]=old==0?1:2;
}
