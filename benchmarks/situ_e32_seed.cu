// Single-site Torch 2.15 Inductor seed and sign draw for a compiled E32 backward.
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/PhiloxUtils.cuh>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <curand_kernel.h>
#include <torch/library.h>

namespace {
__global__ void publish(at::PhiloxCudaState state, int64_t* key, float* signs,
                        const float* equalizer, const float* weights, float* scaled) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 512) {
    scaled[i - 512] = equalizer[i - 512] * weights[i - 512];
    return;
  }
  auto [seed, offset] = at::cuda::philox::unpack(state);
  // randint(INT64_MIN, INT64_MAX, [1]), as lowered by ir.RandomSeeds.
  curandStatePhilox4_32_10_t rng;
  curand_init(seed, 0, offset, &rng);
  const uint4 r = curand4(&rng);
  const uint64_t raw = (static_cast<uint64_t>(r.x) << 32) | r.y;
  const uint64_t k = (raw == UINT64_MAX ? 0 : raw) ^ (1ULL << 63);
  if (i == 0) key[0] = static_cast<int64_t>(k);
  // Reproduce the original tl.rand(key, index) stream, including sign bits.
  curand_init(k, 0, 4ULL * i, &rng);
  const int32_t u = static_cast<int32_t>(curand4(&rng).x);
  signs[i] = static_cast<float>(u ^ (u >> 31)) * 4.6566127342e-10f;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> reserve(
    const at::Tensor& eq, const at::Tensor& w) {
  TORCH_CHECK(eq.is_cuda() && w.device() == eq.device() &&
              eq.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat &&
              eq.dim() == 1 && w.sizes() == eq.sizes() &&
              eq.is_contiguous() && w.is_contiguous() &&
              (eq.numel() == 16384 || eq.numel() == 32768));
  c10::cuda::CUDAGuard guard(eq.device());
  auto key = at::empty({1}, eq.options().dtype(at::kLong));
  auto signs = at::empty({512}, eq.options());
  auto scaled = at::empty(eq.sizes(), eq.options());
  auto* gen = at::cuda::detail::getDefaultCUDAGenerator().get<at::CUDAGeneratorImpl>();
  at::PhiloxCudaState state;
  {
    std::lock_guard<std::mutex> lock(gen->mutex_);
    state = gen->philox_cuda_state(4);
  }
  publish<<<(512 + eq.numel()) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      state, key.data_ptr<int64_t>(), signs.data_ptr<float>(), eq.data_ptr<float>(),
      w.data_ptr<float>(), scaled.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {key, signs, scaled};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(rtx_study, m) {
  m.def("_e32_seed_impl(Tensor eq, Tensor weights) -> (Tensor, Tensor, Tensor)", TORCH_FN(reserve));
}
