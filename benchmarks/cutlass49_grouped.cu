// Optional benchmark adapter for CUTLASS 4.9 SM120 grouped GEMM (see example 79d).
// Non-owning tensor pointers stay fixed until the Python graph has finished.
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace {
using namespace cute;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Out = cutlass::bfloat16_t;
#ifdef RTX_TRIAL_MXFP8
using Input = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using Scale = cutlass::float_ue8m0_t;
constexpr int kBlock = 32, kPacked = 1;
#else
using Input = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Scale = cutlass::float_ue4m3_t;
constexpr int kBlock = 16, kPacked = 2;
#endif
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Group = Shape<int,int,int>;
using Problem = cutlass::gemm::GroupProblemShape<Group>;
using Tile = Shape<_128,_128,_128>;
using Cluster = Shape<_1,_1,_1>;
using Epi = cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, Out, Row*, 8, Out, Row*, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cutlass::Status status) {
  if (status != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(status));
}

struct Plan {
  std::vector<void*> buffers;
  virtual ~Plan() { for (auto p : buffers) cudaFree(p); }
  virtual int run(cudaStream_t stream) = 0;
  void* alloc(size_t bytes) {
    if (!bytes) return nullptr;
    void* ptr;
    check(cudaMalloc(&ptr, bytes));
    buffers.push_back(ptr);
    return ptr;
  }
  template<class T> T* upload(std::vector<T> const& host) {
    size_t bytes = host.size()*sizeof(T);
    auto ptr = static_cast<T*>(alloc(bytes));
    check(cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice));
    return ptr;
  }
};

template<class Schedule> struct Grouped final : Plan {
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, Op, Input, Row*, 16*kPacked, Input, Col*, 16*kPacked, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epi::SharedStorage)>,
      Schedule>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem,Main,Epi>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using SF = typename Main::ElementSF;
  using Layout = typename Main::Sm1xxBlkScaledConfig;
  std::vector<Group> shapes;
  Gemm gemm;
  int run(cudaStream_t stream) override { return int(gemm.run(stream)); }

  Grouped(int raster, int e, int m, int n, int k, const char* a, const char* b,
          const SF* sa, const SF* sb, Out* out, cudaStream_t stream) {
    shapes.assign(e, make_shape(m,n,k));
    auto shape = make_shape(m,n,k,1);
    auto repeat = [&](auto x) { return upload(std::vector<decltype(x)>(e,x)); };
    auto pointers = [&](auto base, size_t stride) {
      std::vector<decltype(base)> ptrs;
      for (int i = 0; i < e; ++i) ptrs.push_back(base + i*stride);
      return upload(ptrs);
    };
    auto as = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideA{}, {m,k,1});
    auto bs = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideB{}, {n,k,1});
    auto ds = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideD{}, {m,n,1});
    typename Gemm::Arguments args{};
    auto fusion = args.epilogue.thread;
    fusion.alpha = 1.f;
    fusion.beta = 0.f;
    cutlass::KernelHardwareInfo hw{};
    check(cudaGetDevice(&hw.device_id));
    check(cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, hw.device_id));
    args = typename Gemm::Arguments{
        cutlass::gemm::GemmUniversalMode::kGrouped, {e, upload(shapes), shapes.data()},
        {reinterpret_cast<const typename Gemm::ElementA**>(pointers(a,m*k/kPacked)), repeat(as),
         reinterpret_cast<const typename Gemm::ElementB**>(pointers(b,n*k/kPacked)), repeat(bs),
         pointers(sa,m*k/kBlock), repeat(Layout::tile_atom_to_shape_SFA(shape)),
         pointers(sb,n*k/kBlock), repeat(Layout::tile_atom_to_shape_SFB(shape))},
        {fusion,pointers(static_cast<const Out*>(out),m*n),repeat(ds),pointers(out,m*n),repeat(ds)},
        hw, {}};
    using Raster = cutlass::gemm::kernel::detail::RasterOrderOptions;
    args.scheduler.raster_order = raster ? Raster::AlongN : Raster::AlongM;
    check(gemm.can_implement(args));
    check(gemm.initialize(args, alloc(Gemm::get_workspace_size(args)), stream));
  }
};
} // namespace

#define RTX_EXPORT extern "C" __attribute__((visibility("default")))
RTX_EXPORT int grouped_block() { return kBlock; }
RTX_EXPORT Plan* grouped_create(int variant, int e, int m, int n, int k, const char* a,
    const char* b, const Scale* sa, const Scale* sb,
    Out* d, cudaStream_t stream) {
  try {
    if (variant & 1)
      return new Grouped<cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong>(
          variant / 2,e,m,n,k,a,b,sa,sb,d,stream);
    return new Grouped<cutlass::gemm::collective::KernelScheduleAuto>(variant / 2,e,m,n,k,a,b,sa,sb,d,stream);
  } catch (std::exception const& ex) {
    std::fprintf(stderr, "CUTLASS grouped setup failed: %s\n", ex.what());
    return nullptr;
  }
}
RTX_EXPORT int grouped_run(Plan* p, cudaStream_t stream) { return p->run(stream); }
RTX_EXPORT void grouped_destroy(Plan* p) { delete p; }
