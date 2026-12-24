// Private extension of installed AITER allgather_vec, Apache-2.0.
#include "ag32_minimal.cuh"
#include <pybind11/pybind11.h>
#include <cstddef>
#include <cstring>
namespace py = pybind11;
static_assert(offsetof(aiter::HandlePrefixLayout,sg_)==16);
static_assert(offsetof(aiter::HandlePrefixLayout,input_buffer)==336);
static_assert(offsetof(aiter::HandlePrefixLayout,self_sg_)==448);

// Access only the unconditionally declared prefix before any build-macro-dependent fields.
struct HandleView {
 int rank_,world_size_;aiter::ARTransport transport_;aiter::RankSignals sg_;
 aiter::Signal* self_sg_;aiter::RankData* rd;
};
static HandleView checked(uint64_t address,uint64_t registered,int rank){
 if(!address||rank<0||rank>=32)throw std::invalid_argument("invalid AG32 handle/rank");
 HandleView h{};
 // memcpy scalar/POD fields; access only the actual std::unordered_map subobject.
 auto* base=reinterpret_cast<const char*>(address);
 std::memcpy(&h.rank_,base,4);std::memcpy(&h.world_size_,base+4,4);
 std::memcpy(&h.transport_,base+12,4);std::memcpy(&h.sg_,base+16,sizeof(h.sg_));
 std::memcpy(&h.self_sg_,base+448,sizeof(h.self_sg_));
 if(h.rank_!=rank||h.world_size_!=32||int(h.transport_)!=1||!h.self_sg_||h.sg_.signals[rank]!=h.self_sg_)
  throw std::invalid_argument("AG32 requires matching 32-rank Fabric handle");
 using Map=std::unordered_map<void*,aiter::RankData*>;
 auto* inputs=reinterpret_cast<Map*>(address+336);
 auto found=inputs->find(reinterpret_cast<void*>(registered));
 if(found==inputs->end())throw std::invalid_argument("AG32 staging not registered");
 h.rd=found->second;return h;
}
static py::dict inspect_handle(uint64_t address, uint64_t registered, int rank) {
    auto h=checked(address,registered,rank);py::dict result;
    int device=-1;HIP_CHECK_ERROR(hipGetDevice(&device));
    hipPointerAttribute_t attrs{};HIP_CHECK_ERROR(hipPointerGetAttributes(&attrs,reinterpret_cast<void*>(registered)));
    if(attrs.device!=device)throw std::invalid_argument("AG32 staging belongs to another GPU");
    aiter::RankData table{};
    HIP_CHECK_ERROR(hipMemcpy(&table,h.rd,sizeof(table),hipMemcpyDeviceToHost));
    if(reinterpret_cast<uint64_t>(table.ptrs[rank])!=registered)throw std::invalid_argument("AG32 registered RankData ABI mismatch");
    for(int peer=0;peer<32;peer++)if(!table.ptrs[peer]||!h.sg_.signals[peer])throw std::invalid_argument("AG32 missing peer pointers");
    result["device"]=device;result["rank_data_self_verified"]=true;
    result["rank"]=h.rank_;result["world"]=h.world_size_;result["transport"]=int(h.transport_);
    result["rank_data"]=reinterpret_cast<uint64_t>(h.rd);
    result["signal"]=reinterpret_cast<uint64_t>(h.self_sg_);
    result["signals_offset"]=offsetof(aiter::HandlePrefixLayout,sg_);
    result["input_map_offset"]=offsetof(aiter::HandlePrefixLayout,input_buffer);
    result["signal_offset"]=offsetof(aiter::HandlePrefixLayout,self_sg_);
    return result;
}
namespace aiter {
using key_t64=unsigned long long;
__device__ __forceinline__ key_t64 merge_top(const key_t64 *src, int lane) {
  key_t64 x=src[lane & 16 ? lane^15 : lane];
#pragma unroll
  for(int d=16;d>0;d/=2) {
    const key_t64 y=__shfl_xor(x,d);
    const bool dir=((lane&32)==0)==((lane&d)==0);
    x=((x>y)==dir)?x:y;
  }
#pragma unroll
  for(int d=32;d>0;d/=2) {
    const key_t64 y=__shfl_xor(x,d);
    x=((x>y)==((lane&d)==0))?x:y;
  }
  return x;
}
__device__ __forceinline__ float sig(float x) {
  return 1.f / (1.f+__builtin_amdgcn_exp2f(-x*1.44269504089f));
}
using byte8= signed char __attribute__((ext_vector_type(8)));
using sum4= int __attribute__((ext_vector_type(4)));
using i4= unsigned __attribute__((ext_vector_type(4)));
using i2= unsigned __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void project_shared(
    const signed char *a,const signed char *w,const float *sa,const float *sw,
    uint16_t *shared,int block,int blocks) {
  const int t=threadIdx.x;
  const int lane=t%16;
  const int sub=t%64/16;
  for (int tile=block*16+t/64;tile<448;tile+=blocks*16) {
    const int col=tile*16+lane;
    const i4 *weight=reinterpret_cast<const i4*>(w+col*192+sub*16);
    const i4 *x=reinterpret_cast<const i4*>(a+lane*192+sub*16);
    sum4 acc[2]={};
#pragma unroll
    for(int k=0;k<3;k++){
      const i4 b=weight[k*4];
#pragma unroll
      for(int j=0;j<2;j++){
        const i4 v=x[(j==0 || lane>=8?0:192)+k*4];
#pragma unroll
        for(int h=0;h<2;h++){
          const i2 left={b[h*2],b[h*2+1]};
          const i2 right={v[h*2],v[h*2+1]};
          acc[j]=__builtin_hcu_mmac_i32_16x16x32_i8(__builtin_bit_cast(byte8,left),__builtin_bit_cast(byte8,right),acc[j]);
        }
      }
    }
    const float ws=sw[col];
#pragma unroll
    for(int j=0;j<2;j++){
#pragma unroll
      for(int h=0;h<4;h++){
        int row=16*j+sub+4*h;
        if(row<24){
          float v=float(acc[j][h])*(ws*sa[row]);
          uint32_t bits=__float_as_uint(v);
          bits+=0x7fffu+((bits>>16)&1u);
          shared[row*7168+col]=bits>>16;
        }
      }
    }
  }
}

template<int Strategy>
__global__ __launch_bounds__(1024,1) void collect_top(
    RankData *peers, RankSignals signals, Signal *self,
    float *logits, uint4 *routed, int rank, int rows,
    const float *bias,float *weights,int *ids,const signed char *a,const signed char *w,
    const float *sa,const float *sw,uint16_t *shared,int comm_blocks) {
  const int t=threadIdx.x,lane=t&63,wave=t>>6;
  const int src=((t/32)+rank)&31;
  const int sub=t&31;
  const auto *remote=static_cast<const uint4*>(peers->ptrs[src]);
  __shared__ float probabilities[896];
  __shared__ key_t64 leaders[256];
  __shared__ key_t64 merged[64];
  __shared__ __align__(16) float scores[896];
  const int row=blockIdx.x;
  if (row >= comm_blocks){
    project_shared(a,w,sa,sw,shared,row-comm_blocks,gridDim.x-comm_blocks);
    return;
  }
  start_sync<32>(signals,self,rank);
  if constexpr (Strategy == 0 || Strategy == 1) {
    if (sub<7) {
      uint4 value=remote[7*row+sub];
      reinterpret_cast<uint4*>(scores)[src*7+sub]=value;
      reinterpret_cast<uint4*>(logits)[row*224+src*7+sub]=value;
    }
    if constexpr (Strategy==0){
      if(sub>=8 && sub<22)routed[row*448+14*src+sub-8]=remote[rows*7+14*row+sub-8];
    }else{
      if(sub<14)routed[row*448+14*src+sub]=remote[rows*7+14*row+sub];
    }
  } else {
    if (row>=rows){
      const int gap=(comm_blocks-rows)*32;
      for(int off=(row-rows)*32+sub;off<rows*14;off+=gap)
          routed[off/14*448+14*src+off%14]=remote[7*rows+off];
      end_sync<32,true>(signals,self,rank);
      return;
    }
    if (sub<7) {
      uint4 value=remote[7*row+sub];
      reinterpret_cast<uint4*>(scores)[src*7+sub]=value;
      reinterpret_cast<uint4*>(logits)[row*224+src*7+sub]=value;
    }
  }
  if constexpr (Strategy==0 || Strategy==2)
    end_sync<32,true>(signals,self,rank);
  else
    __syncthreads();
  key_t64 key=0;
  if(t<896){
    float pr=sig(scores[t]);
    probabilities[t]=pr;
    float score=pr+bias[t];
    score=isnan(score)?-1.e30f:score;
    unsigned raw=__float_as_uint(score==0.f?0.f:score);
    unsigned ordered=raw&0x80000000u?~raw:raw^0x80000000u;
    key=(key_t64(ordered)<<10)|(1023-t);
  }
#pragma unroll
  for(int size=2;size<=64;size*=2){
#pragma unroll
    for(int step=size/2;step;step/=2){
      const key_t64 other=__shfl_xor(key,step);
      const bool dir=((lane&size)==0)==((lane&step)==0);
      key=(key>other)==dir?key:other;
    }
  }
  if(lane<16)leaders[wave*16+lane]=key;
  __syncthreads();
  if(wave<4){
    auto y=merge_top(leaders+wave*64,lane);
    if(lane<16)merged[wave*16+lane]=y;
  }
  __syncthreads();
  if(!wave){
    auto best=merge_top(merged,lane);
    if(lane<16){
      int expert=1023-int(best&1023);
      float prob=probabilities[expert];
      float sum=prob;
#pragma unroll
      for(int i=8;i;i/=2)sum+=__shfl_xor(sum,i,16);
      ids[row*16+lane]=expert;
      weights[row*16+lane]=prob/(sum>0.f?sum:1.f);
    }
  }
  if constexpr (Strategy==1 || Strategy==3)
    end_sync<32,true>(signals,self,rank);
}
}
static void exchange_mlp(uint64_t address,uint64_t logits,uint64_t routed,int rows,uint64_t registered,
    int64_t capacity,uint64_t stream_address,int rank,int blocks,int mode,
    uint64_t bias,uint64_t weights,uint64_t ids,uint64_t a,uint64_t w,uint64_t sa,uint64_t sw,uint64_t shared,int extra){
  if(!a||!w||!sa||!sw||!shared||rows!=24||extra<1||extra>32||!logits||!routed||!registered||!bias||!weights||!ids||(rows!=24&&rows!=48)||capacity<rows*336||
     ((logits|routed|registered)%16)||blocks<rows||blocks>80||
     (mode<2?blocks!=rows:blocks==rows))
    throw std::invalid_argument("unqualified Kimi31 TP32 router");
  auto h=checked(address,registered,rank);
  auto stream=reinterpret_cast<hipStream_t>(stream_address);
#define GO(I) case I: {auto fn=aiter::collect_top<I>;aiter::launch_kernel(aiter::launch_policy::normal_communication,fn,dim3(blocks+extra),dim3(1024),stream,h.rd,h.sg_,h.self_sg_,reinterpret_cast<float*>(logits),reinterpret_cast<uint4*>(routed),rank,rows,reinterpret_cast<const float*>(bias),reinterpret_cast<float*>(weights),reinterpret_cast<int*>(ids),reinterpret_cast<const signed char*>(a),reinterpret_cast<const signed char*>(w),reinterpret_cast<const float*>(sa),reinterpret_cast<const float*>(sw),reinterpret_cast<uint16_t*>(shared),blocks);break;}
  switch(mode){
    GO(0);
    GO(1);
    GO(2);
    GO(3);
    default:throw std::invalid_argument("mode");
  }
  HIP_CHECK_ERROR(hipGetLastError());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("inspect_handle",&inspect_handle);m.def("exchange_mlp",&exchange_mlp);}
