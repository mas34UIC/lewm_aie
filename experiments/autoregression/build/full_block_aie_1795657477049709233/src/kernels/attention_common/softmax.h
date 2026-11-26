#pragma once
#include <cstdint>
// Valid prefix only; exact floor correction followed by convergent rounding.
inline void lewm_softmax_row(const int8_t* scores, uint8_t* out, int valid, const uint16_t* lut) {
  int maximum=-128;
  for(int k=0;k<valid;++k) if(scores[k]>maximum) maximum=scores[k];
  uint32_t weights[3], denominator=0;
  for(int k=0;k<valid;++k) { weights[k]=lut[maximum-scores[k]]; denominator+=weights[k]; }
  const uint32_t reciprocal=(1u<<23)/denominator;
  for(int k=0;k<valid;++k) {
    const uint32_t numerator=weights[k]*256u;
    uint32_t code=(numerator*reciprocal)>>23;
    if((code+1)*denominator<=numerator) ++code;
    const uint32_t remainder=numerator-code*denominator;
    if(2*remainder>denominator || (2*remainder==denominator && (code&1))) ++code;
    out[k]=code>255?255:code;
  }
}
