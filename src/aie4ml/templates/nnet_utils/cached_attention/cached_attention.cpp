#include "cached_attention.h"
#include <cassert>

// Magnitude-based signed nearest-even division. Input cannot be INT32_MIN:
// the importer reserves space for the worst-case 64-channel dot product.
static inline int32_t cached_round(int32_t value, int shift) {
  const uint32_t magnitude = value < 0 ? uint32_t(-value) : uint32_t(value);
  uint32_t base = magnitude >> shift;
  const uint32_t remainder = magnitude & ((1u << shift)-1);
  const uint32_t half = 1u << (shift-1);
  if (remainder > half || (remainder == half && (base & 1))) ++base;
  return value < 0 ? -int32_t(base) : int32_t(base);
}
static inline int8_t cached_clip(int32_t value) {
  return static_cast<int8_t>(value < -128 ? -128 : value > 127 ? 127 : value);
}

template<typename ConfigT>
void cached_attention_kernel<ConfigT>::run(
    input_buffer<typename ConfigT::qkv_t>& qkv,
    input_buffer<int32_t>& control, output_buffer<typename ConfigT::result_t>& output) {
  static_assert(ConfigT::CACHE_BYTES == 8192, "two groups of two K/V tokens per lane");
  const int group = control.data()[0], reset = control.data()[1];
  // Host validates descriptors too. Invalid commands never index or mutate state.
  if (group < 0 || group >= 2 || (reset != 0 && reset != 1)) {
    assert(false && "invalid cache control");
    for (int i=0;i<1024;++i) output.data()[i]=0;
    return;
  }
  if (reset) { length[group]=0; active[group]=true; }
  if (!active[group]) {
    assert(false && "reset required before first token");
    for (int i=0;i<1024;++i) output.data()[i]=0;
    return;
  }
  const int old = length[group], valid = old+1;
  const int8_t* src = qkv.data();
  int8_t* dst = output.data();
  int8_t* cache = state + group*4096;
  // Cache layout: [K/V][head][oldest,newest][channel].
  for (int h=0;h<16;++h) {
    int scores[3]; uint32_t weights[3], probability[3];
    int maximum=-128;
    for (int key=0;key<valid;++key) {
      const int8_t* k = key==old ? src+1024+h*64 : cache+h*128+key*64;
      int32_t sum=0;
      for (int d=0;d<64;++d) sum += int32_t(src[h*64+d])*int32_t(k[d]);
      scores[key]=cached_clip(cached_round(sum+ConfigT::BIAS[h*3+old-key],7));
      if (scores[key]>maximum) maximum=scores[key];
    }
    uint32_t denominator=0;
    for (int key=0;key<valid;++key) {
      weights[key]=ConfigT::EXP_LUT[maximum-scores[key]];
      denominator+=weights[key];
    }
    for (int key=0;key<valid;++key) {
      const uint32_t numerator=weights[key]*256u;
      uint32_t code=numerator/denominator, remainder=numerator%denominator;
      if (2*remainder>denominator || (2*remainder==denominator && (code&1))) ++code;
      probability[key]=code>255 ? 255 : code;
    }
    for (int d=0;d<64;++d) {
      int32_t sum=0;
      for (int key=0;key<valid;++key) {
        const int8_t v=key==old ? src[2048+h*64+d] : cache[2048+h*128+key*64+d];
        sum+=int32_t(probability[key])*int32_t(v);
      }
      dst[h*64+d]=cached_clip(cached_round(sum,8));
    }
  }
  // All reads precede eviction. Append without another quantization.
  for (int kv=0;kv<2;++kv) for (int h=0;h<16;++h) {
    int8_t* history=cache+kv*2048+h*128;
    if (old==2) for (int d=0;d<64;++d) history[d]=history[64+d];
    const int slot=old==0 ? 0 : 1;
    for (int d=0;d<64;++d) history[slot*64+d]=src[(kv+1)*1024+h*64+d];
  }
  length[group]=valid<2 ? valid : 2;
}
