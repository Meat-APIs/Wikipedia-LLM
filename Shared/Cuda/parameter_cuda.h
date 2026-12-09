#ifndef PARAMETER_CUDA_H
#define PARAMETER_CUDA_H

#include <cuda_runtime_api.h>
#include "parameter.h"

#ifdef __cplusplus
extern "C" {
#endif

	cudaError_t Parameter_Init_CUDA(Parameter *parameter, size_t rows, size_t cols);

	cudaError_t Parameter_Free_CUDA(Parameter *parameter);
	
	cudaError_t Parameter_Copy_To_Device(Parameter *dst, const Parameter *src);

	cudaError_t Parameter_Copy_To_Host(Parameter *dst, const Parameter *src);

	cudaError_t Parameter_Fill_CUDA(Parameter *parameter, float val);

	cudaError_t Parameter_Randomize_CUDA(Parameter *parameter, float min, float max);

	cudaError_t Parameter_Zero_Gradient_CUDA(Parameter *parameter);


#ifdef __cplusplus
}
#endif
#endif
