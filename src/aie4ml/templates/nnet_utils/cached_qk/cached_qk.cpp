#include "cached_qk.h"
#include <cassert>
#include "../attention_common/softmax.h"
template<typename ConfigT>
void cached_qk_kernel<ConfigT>::run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, output_buffer<typename ConfigT::out1_t>& out1, output_buffer<typename ConfigT::out2_t>& out2) {
 const int group=in2.data()[0], command=in2.data()[1];
 const int op=command&3, version=command>>2;
 const bool save=op==2, restore=op==3;
 bool valid=group>=0 && group<2 && command>=0 &&
   ((command==0 || command==1) || (ConfigT::SHARED_PREFIX && version>0 && (save || restore)));
 if(valid && save) valid=active[group] && steps[group]==1 && version>prefix_version;
 if(valid && restore) valid=version==prefix_version && prefix_version>0;
 assert(valid); if(!valid) return;
 int8_t* cache=state+group*2048;
 if(command==1) { length[group]=0; steps[group]=0; active[group]=true; }
 if(restore) {
   for(int i=0;i<2048;i+=64) aie::store_v(cache+i,aie::load_v<64>(state+4096+i));
   length[group]=2; steps[group]=2; active[group]=true;
 }
 assert(active[group]); if(!active[group]) return;
 const int old=length[group];
 auto* descriptor=out2.data(); descriptor[0]=group;descriptor[1]=command;descriptor[2]=old;descriptor[3]=old+1;
 const int8_t* src=in1.data();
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
 steps[group]=steps[group]<3?steps[group]+1:3;
 if(save) {
   for(int i=0;i<2048;i+=64) aie::store_v(state+4096+i,aie::load_v<64>(cache+i));
   prefix_version=version;
 }
}
