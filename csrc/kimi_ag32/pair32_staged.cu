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
using BPack = opus::vector_t<uint16_t,8>;
using FPack = opus::vector_t<float,8>;
DINLINE float to_float(std::uint16_t bits) {
    return __builtin_bit_cast(float, std::uint32_t(bits) << 16);
}

DINLINE std::uint16_t to_bf16(float x) {
    // Opus fp32_to_bf16_rtn_raw, the boundary conversion in the installed AR.
    auto bits = __builtin_bit_cast(std::uint32_t, x);
    if (~bits & 0x7f800000u) {
        bits += 0x7fffu + ((bits >> 16) & 1u);
    } else if (bits & 0xffffu) {
        bits |= 0x10000u;
    }
    return static_cast<std::uint16_t>(bits >> 16);
}

template<int lanes>
__global__ __launch_bounds__(lanes*32,1) void local_pair(RankData* peers, RankSignals signals, Signal* self,
        BPack* latent, BPack* shared, int rank, int part) {
    const int lane = threadIdx.x % lanes;
    const int source = threadIdx.x / lanes;
    const int peer = (source + rank) % 32;
    const auto* input = reinterpret_cast<const BPack*>(peers->ptrs[peer]);
    auto* remote = reinterpret_cast<BPack*>(signals.signals[rank/8*8 + source%8] + 1);
    auto* temp = reinterpret_cast<BPack*>(self + 1);
    __shared__ BPack scratch[lanes*32];
    start_sync<32>(signals,self,rank);
    const int stride = gridDim.x * lanes;
    const int tid = blockIdx.x * lanes + lane;
    for (int off = tid; off < part*3; off += stride) {
        int idx = off < part ? rank*part + off : (31+2*rank)*part + off;
        scratch[threadIdx.x] = input[idx];
        __syncthreads();
        if (source == 0) {
            FPack acc;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = to_float(scratch[lane][j]);
            #pragma unroll
            for (int i = 1; i < 32; ++i) {
                BPack value = scratch[i*lanes+lane];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[j] += to_float(value[j]);
            }
            BPack value;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                value[j] = to_bf16(acc[j]);
            temp[off] = value;
        }
        __syncthreads();
    }
    end_sync<32>(signals,self,rank);
    for (int off = tid + source/8*stride; off < part*3; off += 4*stride) {
        BPack value = remote[off];
        if (off < part) latent[(source%8)*part+off] = value;
        else shared[(source%8)*2*part+off-part] = value;
    }
}
}
namespace aiter {
template<int lanes>
__global__ __launch_bounds__(lanes*32,1) void local_pair_t6(RankData* peers, RankSignals signals, Signal* self,
        BPack* latent, BPack* shared, int rank, int part) {
    const int lane = threadIdx.x % lanes;
    const int source = threadIdx.x / lanes;
    const int peer = (source + rank) % 32;
    const auto* input = reinterpret_cast<const BPack*>(peers->ptrs[peer]);
    auto* remote = reinterpret_cast<BPack*>(signals.signals[rank/8*8 + source%8] + 1);
    auto* temp = reinterpret_cast<BPack*>(self + 1);
    __shared__ BPack scratch[lanes*32];
    start_sync<32>(signals,self,rank);
    const int stride = gridDim.x * lanes;
    const int tid = blockIdx.x * lanes + lane;
    for (int off = tid; off < part*3; off += stride) {
        int idx = off < part ? rank*part + off : (31+2*rank)*part + off;
        scratch[threadIdx.x] = input[idx];
        __syncthreads();
        if (threadIdx.x < lanes * 4) {
            const auto* data = reinterpret_cast<const uint32_t*>(scratch) + threadIdx.x;
            uint32_t word = data[0];
            float even = to_float(uint16_t(word));
            float odd = to_float(uint16_t(word >> 16));
            #pragma unroll
            for (int i = 1; i < 32; ++i) {
                word = data[i * lanes * 4];
                even += to_float(uint16_t(word));
                odd += to_float(uint16_t(word >> 16));
            }
            reinterpret_cast<uint32_t*>(temp)[(off - lane) * 4 + threadIdx.x] =
                uint32_t(to_bf16(even)) | (uint32_t(to_bf16(odd)) << 16);
        }
        __syncthreads();
    }
    end_sync<32>(signals,self,rank);
    for (int off = tid + source/8*stride; off < part*3; off += 4*stride) {
        BPack value = remote[off];
        if (off < part) latent[(source%8)*part+off] = value;
        else shared[(source%8)*2*part+off-part] = value;
    }
}
}
static void pair32_staged(uint64_t address,uint64_t left,uint64_t right,
                   int rows,uint64_t registered,int64_t capacity,uint64_t stream_address,int rank,int blocks,int lanes) {
    if (!left || !right || !registered || (rows < 24 || !((rows % 24 == 0 && rows <= 768) || (rows % 32 == 0 && rows <= 1024))) ||
        (left|right|registered)%16 || rows*21504>capacity || blocks<1 || blocks>80 ||
        (lanes!=8 && lanes!=16))
        throw std::invalid_argument("invalid BF16 TP32 DP4 pair geometry");
    auto h=checked(address,registered,rank);
    hipStream_t stream=reinterpret_cast<hipStream_t>(stream_address);
    auto fn = lanes==16 ? aiter::local_pair<16> : aiter::local_pair<8>;
    int part=rows*14;
    if ((rows == 24 && blocks == 64 && lanes == 8) ||
        (rows == 48 && blocks == 80 && lanes == 8)) {
        fn = aiter::local_pair_t6<16>;
        blocks = rows == 24 ? 48 : 64;
        lanes = 16;
    }
    dim3 block(lanes*32),grid(std::min(blocks,part*3/lanes));
    aiter::launch_kernel(aiter::launch_policy::normal_communication, fn,grid,block,stream,h.rd,h.sg_,h.self_sg_,
        reinterpret_cast<aiter::BPack*>(left),reinterpret_cast<aiter::BPack*>(right),rank,part);
    HIP_CHECK_ERROR(hipGetLastError());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.attr("max_rows") = 1024;m.def("inspect_handle",&inspect_handle);m.def("pair32_staged",&pair32_staged);}
