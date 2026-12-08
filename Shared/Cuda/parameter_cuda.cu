#include <cuda_runtime.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "parameter_cuda.h"
#include "cuda_common.h"

cudaError_t Parameter_Init_CUDA(Parameter *parameter, size_t rows, size_t cols)
{
	parameter->rows = rows;
	parameter->cols = cols;

    parameter->value = NULL;
    parameter->gradient = NULL;
    parameter->first_moment = NULL;
    parameter->second_moment = NULL;

	size_t bytes = rows * cols * sizeof(float);
	cudaError_t result;

	// allocations
	result = cudaMalloc((void**)&parameter->value, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMalloc((void**)&parameter->gradient, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMalloc((void**)&parameter->first_moment, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMalloc((void**)&parameter->second_moment, bytes);
	if(result != cudaSuccess)
		goto fail;

	// set all to zero
	result = cudaMemset(parameter->value, 0, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMemset(parameter->gradient, 0, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMemset(parameter->first_moment, 0, bytes);
	if(result != cudaSuccess)
		goto fail;
	result = cudaMemset(parameter->second_moment, 0, bytes);
	if(result != cudaSuccess)
		goto fail;

	return result;

fail:
	Parameter_Free_CUDA(parameter);
    return result;
}

cudaError_t Parameter_Free_CUDA(Parameter *parameter)
{
	cudaError_t err = cudaSuccess;
	cudaError_t result;

	result = cudaFree(parameter->value);
	if(result == cudaSuccess)
		parameter->value = NULL;
	else if (err == cudaSuccess)
		err = result;

	result = cudaFree(parameter->gradient);
	if(result == cudaSuccess)
		parameter->gradient = NULL;
	else if (err == cudaSuccess)
		err = result;

	result = cudaFree(parameter->first_moment);
	if(result == cudaSuccess)
		parameter->first_moment = NULL;
	else if (err == cudaSuccess)
		err = result;

	result = cudaFree(parameter->second_moment);
	if(result == cudaSuccess)
		parameter->second_moment = NULL;
	else if (err == cudaSuccess)
		err = result;

	return err;
}

cudaError_t Parameter_Copy_To_Device(Parameter *dst, const Parameter *src)
{
	cudaError_t result;
	size_t bytes = dst->rows * dst->cols * sizeof(float);

	result = cudaMemcpy(dst->value, src->value, bytes, cudaMemcpyHostToDevice);
	if(result != cudaSuccess)
		return result;

	result = cudaMemcpy(dst->gradient, src->gradient, bytes, cudaMemcpyHostToDevice);
	if(result != cudaSuccess)
		return result;

	result = cudaMemcpy(dst->first_moment, src->first_moment, bytes, cudaMemcpyHostToDevice);
	if(result != cudaSuccess)
		return result;

	return cudaMemcpy(dst->second_moment, src->second_moment, bytes, cudaMemcpyHostToDevice);
}

cudaError_t Parameter_Copy_To_Host(Parameter *dst, const Parameter *src)
{
	cudaError_t result;
	size_t bytes = dst->rows * dst->cols * sizeof(float);

	result = cudaMemcpy(dst->value, src->value, bytes, cudaMemcpyDeviceToHost);
	if(result != cudaSuccess)
		return result;

	result = cudaMemcpy(dst->gradient, src->gradient, bytes, cudaMemcpyDeviceToHost);
	if(result != cudaSuccess)
		return result;

	result = cudaMemcpy(dst->first_moment, src->first_moment, bytes, cudaMemcpyDeviceToHost);
	if(result != cudaSuccess)
		return result;

	return cudaMemcpy(dst->second_moment, src->second_moment, bytes, cudaMemcpyDeviceToHost);
}

__global__ void Parameter_Fill_Kernel(float *value, size_t n, float val)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
		value[i] = val;
}

cudaError_t Parameter_Fill_CUDA(Parameter *parameter, float val)
{
	size_t n = parameter->rows * parameter->cols;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads-1) / threads;

	Parameter_Fill_Kernel<<<blocks, threads>>>(parameter->value, n, val);

	return cudaGetLastError();
}

cudaError_t Parameter_Randomize_CUDA(Parameter *parameter, float min, float max)
{
	size_t n = parameter->rows * parameter->cols;
	size_t bytes = n * sizeof(float);

	float *host = (float*)malloc(bytes);
	if (host == NULL)
		return cudaErrorMemoryAllocation;

	for(size_t i = 0; i < n; i++)
		host[i] = min + ((float)rand() / RAND_MAX) * (max - min);

	cudaError_t result = cudaMemcpy(parameter->value, host, bytes, cudaMemcpyHostToDevice);

	free(host);
	return result;
}

cudaError_t Parameter_Zero_Gradient_CUDA(Parameter *parameter)
{
	return cudaMemset(parameter->gradient, 0, parameter->rows * parameter->cols * sizeof(float));	
}
