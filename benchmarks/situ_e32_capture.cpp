// Torch 2.15 creates the Philox graph state lazily. Allocate it before the
// first stream fork without advancing any training RNG counters.
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <torch/library.h>

namespace {
void initialize() {
  auto* gen = at::cuda::detail::getDefaultCUDAGenerator().get<at::CUDAGeneratorImpl>();
  std::lock_guard<std::mutex> lock(gen->mutex_);
  (void)gen->philox_cuda_state(0);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(rtx_study, m) {
  m.def("e32_capture_init() -> ()", TORCH_FN(initialize));
}
