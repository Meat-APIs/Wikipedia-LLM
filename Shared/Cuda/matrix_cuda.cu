#include <cuda_runtime.h>
#include <stddef.h>

#include "matrix_cuda.h"
#include "matrix.h"
#include "cuda_common.h"

cudaError_t Matrix_Init_CUDA(Matrix *mat, size_t rows, size_t cols)
{
	mat->rows = rows;
	mat->row_stride = cols;
	mat->cols = cols;
	
	return cudaMalloc((void **)&mat->data, (size_t)rows * cols * sizeof(float));
}

cudaError_t Matrix_Free_CUDA(Matrix *mat) {
	cudaError_t result = cudaFree(mat->data);
	if(result == cudaSuccess)
		mat->data = NULL;
	
	return result;
}

cudaError_t Matrix_Copy_To_Device(Matrix *dst, const Matrix *src)
{
	return cudaMemcpy2D(dst->data, dst->row_stride * sizeof(float), src->data, src->row_stride * sizeof(float), src->cols * sizeof(float), src->rows, cudaMemcpyHostToDevice);
}

cudaError_t Matrix_Copy_To_Host(Matrix *dst, const Matrix *src)
{
	return cudaMemcpy2D(dst->data, dst->row_stride * sizeof(float), src->data, src->row_stride * sizeof(float), src->cols * sizeof(float), src->rows, cudaMemcpyDeviceToHost);
}

cudaError_t Matrix_Zero_CUDA(Matrix *mat)
{
	return cudaMemset2D(mat->data, mat->row_stride * sizeof(float), 0, mat->cols * sizeof(float), mat->rows);
}

__global__ void Matrix_Scale_Kernel(float *data, size_t rows, size_t cols, size_t row_stride, float scale)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < rows * cols)
	{
		size_t row = i / cols;
		size_t col = i % cols;

		data[row * row_stride + col] *= scale;
	}
}

cudaError_t Matrix_Scale_CUDA(Matrix *mat, float scale)
{
	size_t n = (size_t)mat->rows * mat->cols;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads-1) / threads;

	Matrix_Scale_Kernel<<<blocks, threads>>>(mat->data, mat->rows, mat->cols, mat->row_stride, scale);

	return cudaGetLastError();
}

__global__ void Matrix_Add_Kernel(const float *a, const float *b, float *out, size_t rows, size_t cols, size_t stride_a, size_t stride_b, size_t stride_out)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < rows * cols)
	{
		size_t row = i / cols;
		size_t col = i % cols;

		out[row * stride_out + col] = a[row * stride_a + col] + b[row * stride_b + col];

	}
}

cudaError_t Matrix_Add_CUDA(const Matrix *a, const Matrix *b, Matrix *out)
{
	size_t n = (size_t)a->rows * a->cols;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads-1) / threads;

	Matrix_Add_Kernel<<<blocks, threads>>>(a->data, b->data, out->data, a->rows, a->cols, a->row_stride, b->row_stride, out->row_stride);

	return cudaGetLastError();
}

// a = n * k
// b = k * m
__global__ void Matrix_Multiply_Kernel(const float *a, const float *b, float *out, size_t n, size_t k, size_t m, size_t stride_a, size_t stride_b, size_t stride_out, int tile_width, int transpose_a, int transpose_b, int accumulate)
{
	__shared__ float a_shared[MAX_TILE_WIDTH][MAX_TILE_WIDTH];
	__shared__ float b_shared[MAX_TILE_WIDTH][MAX_TILE_WIDTH];

	size_t row = blockIdx.y * blockDim.y + threadIdx.y;
	size_t col = blockIdx.x * blockDim.x + threadIdx.x;
	float sum = 0.0f;

	for(int i = 0; i < (k + tile_width - 1) / tile_width; i++)
	{
		size_t b_row = i * tile_width + threadIdx.y;
		size_t a_col = i * tile_width + threadIdx.x;

		if(row < n && a_col < k)
			a_shared[threadIdx.y][threadIdx.x] = transpose_a ? a[a_col * stride_a + row] : a[row * stride_a + a_col];
		else
			a_shared[threadIdx.y][threadIdx.x] = 0;

		if(col < m && b_row < k)
			b_shared[threadIdx.y][threadIdx.x] = transpose_b ? b[col * stride_b + b_row] : b[b_row * stride_b + col];
		else
			b_shared[threadIdx.y][threadIdx.x] = 0;

		__syncthreads();

		for(int j = 0; j < tile_width; j++)
		{
			sum += a_shared[threadIdx.y][j] * b_shared[j][threadIdx.x];
		}

		__syncthreads();
	}

	if(row < n && col < m)
		if(accumulate)
			out[row * stride_out + col] += sum;	
		else
			out[row * stride_out + col] = sum;
			
}

cudaError_t Matrix_Multiply_CUDA(const Matrix *a, const Matrix *b, Matrix *out, int tile_width, int transpose_a, int transpose_b, int accumulate)
{
	size_t n = transpose_a ? a->cols : a->rows;
	size_t k = transpose_a ? a->rows : a->cols;
	size_t m = transpose_b ? b->rows : b->cols;
	
	dim3 threads(tile_width, tile_width);
	dim3 blocks((m + tile_width - 1) / tile_width, (n + tile_width - 1)/tile_width);

	Matrix_Multiply_Kernel<<<blocks, threads>>>(a->data, b->data, out->data, n, k, m, a->row_stride, b->row_stride, out->row_stride, tile_width, transpose_a, transpose_b, accumulate);

	return cudaGetLastError();
}
