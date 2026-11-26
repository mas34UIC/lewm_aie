#pragma once
#include <adf.h>
using namespace adf;
class rollout_scatter_0 { public: void run(input_buffer<int8>& frame, output_stream<int8>* shard); static void registerKernelClass() { REGISTER_FUNCTION(rollout_scatter_0::run); } };
class rollout_scatter_1 { public: void run(input_buffer<int8>& frame, output_stream<int8>* shard); static void registerKernelClass() { REGISTER_FUNCTION(rollout_scatter_1::run); } };
class rollout_gather { public: void run(input_buffer<int8>& shard0, input_buffer<int8>& shard1, input_buffer<int8>& shard2, input_buffer<int8>& shard3, input_buffer<int8>& shard4, input_buffer<int8>& shard5, output_stream<int8>* frame); static void registerKernelClass() { REGISTER_FUNCTION(rollout_gather::run); } };
