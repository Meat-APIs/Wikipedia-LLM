#ifndef MATRIX_CUDA_H
#define MATRIX_CUDA_H

#include <cuda_runtime_api.h>
#include "matrix.h"

#ifdef __cplusplus
extern "C" {
#endif

	cudaError_t Matrix_Init_CUDA(Matrix *mat, int rows, int cols);

	cudaError_t Matrix_Free_CUDA(Matrix *mat);

	cudaError_t Matrix_Copy_To_Device(Matrix *dst, const Matrix *src);
	cudaError_t Matrix_Copy_To_Host(Matrix *dst, const Matrix *src);

	cudaError_t Matrix_Zero_CUDA(Matrix *mat);
	cudaError_t Matrix_Scale_CUDA(Matrix *mat, float scale);

	cudaError_t Matrix_Add_CUDA(const Matrix *a, const Matrix *b, Matrix *out);

	cudaError_t Matrix_Multiply_CUDA(const Matrix *a, const Matrix *b, Matrix *out, int tile_width);

#ifdef __cplusplus
}
#endif

#endif
