#include <cuda_runtime.h>
#include <string.h>

#include "tensor_cuda.h"
#include "cuda_common.h"

cudaError_t Tensor_Init_CUDA(Tensor *tensor, const size_t shape[4], const size_t strides[4])
{
	memcpy(tensor->shape, shape, 4 * sizeof(size_t));
	memcpy(tensor->strides, strides, 4 * sizeof(size_t));
	
	tensor->size = 1;
	int i = 0;
	while(i < 4 && shape[i] != 0)
	{
		tensor->size *= shape[i++];
	}
	tensor->rank = i;

	cudaError_t result = cudaMalloc((void **)&tensor->data, tensor->size * sizeof(float));
	if(result != cudaSuccess)
		return result;

	result = cudaMemset(tensor->data, 0, tensor->size * sizeof(float));
	if(result != cudaSuccess)
		Tensor_Free_CUDA(tensor);

	return result;
}

cudaError_t Tensor_Free_CUDA(Tensor *tensor)
{
	cudaError_t result = cudaFree(tensor->data);
	if(result == cudaSuccess)
		tensor->data = NULL;

	return result;
}

cudaError_t Tensor_Copy_To_Device(Tensor *dst, const Tensor *src)
{
	return cudaMemcpy(dst->data, src->data, dst->size * sizeof(float), cudaMemcpyHostToDevice);
}

cudaError_t Tensor_Copy_To_Host(Tensor *dst, const Tensor *src)
{
	return cudaMemcpy(dst->data, src->data, dst->size * sizeof(float), cudaMemcpyDeviceToHost);
}

cudaError_t Tensor_Copy_CUDA(Tensor *dst, const Tensor *src)
{
    return cudaMemcpy(dst->data, src->data, dst->size * sizeof(float), cudaMemcpyDeviceToDevice);
}

cudaError_t Tensor_Zero_CUDA(Tensor *tensor)
{
	return cudaMemset(tensor->data, 0, tensor->size * sizeof(float));
}

__global__ void Tensor_Scale_Kernel(float *data, size_t n, float scale)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
		data[i] *= scale;
}

cudaError_t Tensor_Scale_CUDA(Tensor *tensor, float scale)
{
	size_t n = tensor->size;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1)/threads;

	Tensor_Scale_Kernel<<<blocks, threads>>>(tensor->data, n, scale);

	return cudaGetLastError();
}

__global__ void Tensor_Add_Kernel(const float *a, const float *b, size_t n, float *out)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
		out[i] = a[i] + b[i];
}

cudaError_t Tensor_Add_CUDA(const Tensor *a, const Tensor *b, Tensor *out)
{
	size_t n = a->size;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1)/threads;

	Tensor_Add_Kernel<<<blocks, threads>>>(a->data, b->data, n, out->data);

	return cudaGetLastError();
}
