#ifndef TENSOR_CUDA_H
#define TENSOR_CUDA_H

#include <cuda_runtime_api.h>
#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t Tensor_Init_CUDA(Tensor *tensor, const size_t shape[4], const size_t stride[4]);

cudaError_t Tensor_Free_CUDA(Tensor *tensor);

cudaError_t Tensor_Copy_To_Device(Tensor *dst, const Tensor *src);

cudaError_t Tensor_Copy_To_Host(Tensor *dst, const Tensor *src);

cudaError_t Tensor_Copy_CUDA(Tensor *dst, const Tensor *src);

cudaError_t Tensor_Zero_CUDA(Tensor *tensor);

cudaError_t Tensor_Scale_CUDA(Tensor *tensor, float scale);

cudaError_t Tensor_Add_CUDA(const Tensor *a, const Tensor *b, Tensor *out);

#ifdef __cplusplus
}
#endif
#endif
