// perceptron.cu
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>  // for current stream

// CUDA kernel: y[i] = sum_k X[i,k] * w[k] + b
__global__ void perceptron_kernel(const float* __restrict__ X,const float* __restrict__ w,const float   b,float* __restrict__ y,int N, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // sample index
    if (i >= N) return;
    float sum = 0.0f;
    int base = i * D;
    #pragma unroll 4
    for (int k = 0; k < D; ++k) {
        sum += X[base + k] * w[k];
    }
    y[i] = sum + b;
}

// Wrapper callable from Python
torch::Tensor perceptron_calc(torch::Tensor X, torch::Tensor w, torch::Tensor b)
{
    TORCH_CHECK(X.is_cuda() && w.is_cuda(), "X and w must be CUDA tensors.");
    TORCH_CHECK(X.scalar_type()==torch::kFloat32 &&
                w.scalar_type()==torch::kFloat32,
                "X and w must be float32.");
    TORCH_CHECK(b.scalar_type()==torch::kFloat32,
                "b must be float32 (scalar or 1-element).");

    TORCH_CHECK(X.dim()==2, "X must be 2D (N,D).");
    TORCH_CHECK(w.dim()==1, "w must be 1D (D,).");
    TORCH_CHECK(X.size(1)==w.size(0), "Feature dim mismatch: X.shape[1] == w.shape[0].");

    // All on same device
    TORCH_CHECK(w.get_device()==X.get_device(), "w must be on the same device as X.");
    // b can be CPU or CUDA; we read its value
    float b_val;
    if (b.dim()==0) {
        b_val = b.item<float>();
    } else {
        TORCH_CHECK(b.dim()==1 && b.size(0)==1, "b must be scalar or shape (1,).");
        // if b is CUDA, ensure same device; if CPU, item<>() would have worked too
        if (b.is_cuda()) {
            TORCH_CHECK(b.get_device()==X.get_device(), "b must be on the same device as X.");
            b_val = b.contiguous().data_ptr<float>()[0];
        } else {
            b_val = b.item<float>();
        }
    }

    const int N = static_cast<int>(X.size(0));
    const int D = static_cast<int>(X.size(1));

    c10::cuda::CUDAGuard guard(X.get_device());  // set device
    auto Xc = X.contiguous();
    auto wc = w.contiguous();
    auto y  = torch::empty({N}, X.options());

    const float* pX = Xc.data_ptr<float>();
    const float* pw = wc.data_ptr<float>();
    float* py       = y.data_ptr<float>();

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    if (blocks == 0) blocks = 1;

    auto stream = at::cuda::getCurrentCUDAStream();  // launch on current stream
    perceptron_kernel<<<blocks, threads, 0, stream>>>(
        pX, pw, b_val, py, N, D
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();  // catches launch errors

    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("perceptron_calc", &perceptron_calc, "Perceptron forward (C=1) (CUDA)");
}
