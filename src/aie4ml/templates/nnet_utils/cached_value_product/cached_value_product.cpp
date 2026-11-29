#include "cached_value_product.h"
#include <cassert>
#include "../attention_common/softmax.h"
// Keep tile arithmetic APIs out of headers parsed by the graph host compiler.
template<typename ConfigT>
cached_value_product_kernel<ConfigT>::cached_value_product_kernel(int8_t (&storage)[ConfigT::STATE_BYTES])
    : state(storage) {
 aie::set_rounding(aie::rounding_mode::conv_even);
 aie::set_saturation(aie::saturation_mode::saturate);
}

template<typename ConfigT>
void cached_value_product_kernel<ConfigT>::run(input_buffer<typename ConfigT::in1_t>& in1, input_buffer<typename ConfigT::in2_t>& in2, input_buffer<typename ConfigT::in3_t>& in3, output_buffer<typename ConfigT::out1_t>& out1) {
 const int* desc=in3.data(); const int group=desc[0],old=desc[2];
 assert(group>=0 && group<2 && old>=0 && old<=2 && desc[3]==old+1);
 if(group<0 || group>=2 || old<0 || old>2 || desc[3]!=old+1) return;
 const int command=desc[1],op=command&3,version=command>>2;
 const bool save=op==2,restore=op==3;
 bool valid=command>=0 && ((command==0 || command==1) ||
   (ConfigT::SHARED_PREFIX && version>0 && (save || restore)));
 if(valid && save) valid=steps[group]==1 && old==1 && version>prefix_version;
 if(valid && restore) valid=old==2 && version==prefix_version && prefix_version>0;
 assert(valid); if(!valid) return;
 if(command==1) steps[group]=0;
 // old=0 on reset excludes all old state; no clearing is required.
 const int8_t* src=in1.data()+2048; int8_t* cache=state+group*2048;
 if(restore) {
   for(int i=0;i<2048;i+=64) aie::store_v(cache+i,aie::load_v<64>(state+4096+i));
   steps[group]=2;
 }
 for(int h=0;h<16;++h) {
   const auto current=aie::unpack(aie::load_v<64>(src+h*64));
   auto acc=aie::mul<acc32>(current,aie::broadcast<int16_t,64>(int16_t(in2.data()[h*3+old])));
   if(old>=1) acc=aie::mac(acc,aie::unpack(aie::load_v<64>(cache+h*128)),aie::broadcast<int16_t,64>(int16_t(in2.data()[h*3])));
   if(old==2) acc=aie::mac(acc,aie::unpack(aie::load_v<64>(cache+h*128+64)),aie::broadcast<int16_t,64>(int16_t(in2.data()[h*3+1])));
   aie::store_v(out1.data()+h*64,acc.template to_vector<int8_t>(8));
   if(old==2) aie::store_v(cache+h*128,aie::load_v<64>(cache+h*128+64));
   aie::store_v(cache+h*128+(old==0?0:64),aie::load_v<64>(src+h*64));
 }
 steps[group]=steps[group]<3?steps[group]+1:3;
 if(save) {
   for(int i=0;i<2048;i+=64) aie::store_v(state+4096+i,aie::load_v<64>(cache+i));
   prefix_version=version;
 }

}
