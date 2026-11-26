#include "rollout_adapters.h"
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
void rollout_scatter_0::run(input_buffer<int8>& frame, output_stream<int8>* shard) {
 for (int j=0;j<768;j+=16) writeincr(shard, aie::load_v<16>(frame.data()+0+j));
}
void rollout_scatter_1::run(input_buffer<int8>& frame, output_stream<int8>* shard) {
 for (int j=0;j<768;j+=16) writeincr(shard, aie::load_v<16>(frame.data()+0+j));
}
void rollout_gather::run(input_buffer<int8>& shard0, input_buffer<int8>& shard1, input_buffer<int8>& shard2, input_buffer<int8>& shard3, input_buffer<int8>& shard4, input_buffer<int8>& shard5, output_stream<int8>* frame) {
 alignas(32) int8 values[768];
 for(int j=0;j<32;j+=16) aie::store_v(values+0+j, aie::load_v<16>(shard0.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+192+j, aie::load_v<16>(shard0.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+384+j, aie::load_v<16>(shard0.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+576+j, aie::load_v<16>(shard0.data()+96+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+32+j, aie::load_v<16>(shard1.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+224+j, aie::load_v<16>(shard1.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+416+j, aie::load_v<16>(shard1.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+608+j, aie::load_v<16>(shard1.data()+96+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+64+j, aie::load_v<16>(shard2.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+256+j, aie::load_v<16>(shard2.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+448+j, aie::load_v<16>(shard2.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+640+j, aie::load_v<16>(shard2.data()+96+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+96+j, aie::load_v<16>(shard3.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+288+j, aie::load_v<16>(shard3.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+480+j, aie::load_v<16>(shard3.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+672+j, aie::load_v<16>(shard3.data()+96+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+128+j, aie::load_v<16>(shard4.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+320+j, aie::load_v<16>(shard4.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+512+j, aie::load_v<16>(shard4.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+704+j, aie::load_v<16>(shard4.data()+96+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+160+j, aie::load_v<16>(shard5.data()+0+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+352+j, aie::load_v<16>(shard5.data()+32+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+544+j, aie::load_v<16>(shard5.data()+64+j));
 for(int j=0;j<32;j+=16) aie::store_v(values+736+j, aie::load_v<16>(shard5.data()+96+j));
 for(int i=0;i<768;i+=16) writeincr(frame,aie::load_v<16>(values+i));
}
