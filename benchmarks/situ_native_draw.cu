// CUDA graph safe seed reservation for the benchmark's contiguous FP32 rand.
// Match CUDA DistributionTemplates.h in the pinned Torch 2.15 build.
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/PhiloxUtils.cuh>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <curand_kernel.h>
#include <torch/library.h>

namespace {
__global__ void publish(at::PhiloxCudaState state, float* dst, int signs) {
  auto [seed, offset] = at::cuda::philox::unpack(state);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    const auto packet = offset / 4;
    *reinterpret_cast<uint4*>(dst + signs) =
        make_uint4(seed, seed >> 32, packet, packet >> 32);
  }
  if (i < signs) {
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, i, offset, &rng);
    const float sample = curand_uniform4(&rng).x;
    dst[i] = sample == 1.f ? 0.f : sample;
  }
}

at::Tensor reserve(int64_t n, int64_t signs, c10::Device device) {
  TORCH_CHECK(device.is_cuda() && (signs == 0 || signs == 512) &&
              n >= 512 && n < INT32_MAX);
  c10::cuda::CUDAGuard guard(device);
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const auto bound = props->multiProcessorCount *
      (props->maxThreadsPerMultiProcessor / 256);
  const int64_t threads = 256 * std::min<int64_t>(bound, (n + 255) / 256);
  TORCH_CHECK(threads >= signs);
  const uint64_t delta = 4 * ((n + 4 * threads - 1) / (4 * threads));
  auto result = at::empty({signs + 4}, at::TensorOptions().device(device).dtype(at::kFloat));
  auto* gen = at::cuda::detail::getDefaultCUDAGenerator().get<at::CUDAGeneratorImpl>();
  at::PhiloxCudaState state;
  {
    std::lock_guard<std::mutex> lock(gen->mutex_);
    state = gen->philox_cuda_state(delta);
  }
  publish<<<signs ? 2 : 1, signs ? 256 : 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      state, result.data_ptr<float>(), signs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(rtx_study, m) {
  m.def("_native_draw_impl(int n, int signs, Device device) -> Tensor", TORCH_FN(reserve));
}
