#include <cuda_runtime.h>
#include <math.h>

#include "neural_cuda.h"
#include "matrix_cuda.h"
#include "tensor_cuda.h"
#include "parameter_cuda.h"
#include "cuda_common.h"

// constants for gelu calculations
static const float GELU_A = 0.7978845608f; // sqrt(2/pi)
static const float GELU_B = 0.044715;

// Neural network math & activation functions
__global__ void SoftMax_Kernel(const float *input, float *output, size_t num_vectors, size_t dim)
{
	__shared__ float temp[8][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
	
	size_t row = (size_t)blockIdx.x * blockDim.y + ty;
	
	size_t offset = row * dim;

	// max calculation
	float max = -INFINITY;
	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			if(input[offset + i] > max)
				max = input[offset + i];
		}
	}

	temp[ty][tx] = max;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride && temp[ty][tx] < temp[ty][tx + stride])
			temp[ty][tx] = temp[ty][tx + stride];
		
		__syncthreads();
	}

	max = temp[ty][0];
	__syncthreads();

	// exponent and sum calculation
	float sum = 0.0f;

	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			output[offset + i] = expf(input[offset + i] - max);
			sum += output[offset + i];
		}
	}

	temp[ty][tx] = sum;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	sum = temp[ty][0];

	// normalize
	if (row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			output[offset + i] /= sum;
	}
}

cudaError_t SoftMax_CUDA(const Tensor *input, Tensor *output)
{
	size_t dim = input->shape[input->rank - 1];
	size_t num_vectors = input->size / dim;

	dim3 threads = dim3(32, 8);
	int blocks = (num_vectors + threads.y - 1) / threads.y;

	SoftMax_Kernel<<<blocks, threads>>>(input->data, output->data, num_vectors, dim);

	return cudaGetLastError();
}


__global__ void SoftMax_Backward_Kernel(const float *output, const float *grad_output, float *grad_input, size_t num_vectors, size_t dim)
{
	__shared__ float temp[8][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
	
	size_t row = (size_t)blockIdx.x * blockDim.y + ty;
	
	size_t offset = row * dim;

	float dot_prod = 0.0f;
	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			dot_prod += grad_output[offset + i] * output[offset + i];
	}

	temp[ty][tx] = dot_prod;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	dot_prod = temp[ty][0];

	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			grad_input[offset + i] = output[offset + i] * (grad_output[offset + i] - dot_prod);
	}
}

cudaError_t SoftMax_Backward_CUDA(const Tensor *output, const Tensor *grad_output, Tensor *grad_input)
{
	size_t dim = output->shape[output->rank - 1];
	size_t num_vectors = output->size / dim;

	dim3 threads = dim3(32, 8);
	int blocks = (num_vectors + threads.y - 1) / threads.y;

	SoftMax_Backward_Kernel<<<blocks, threads>>>(output->data, grad_output->data, grad_input->data, num_vectors, dim);

	return cudaGetLastError();
}

__global__ void GELU_Kernel(const float *input, float *output, size_t n)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
	{
		float x = input[i];
		output[i] = x / 2 * (1 + tanhf(GELU_A * (x + GELU_B * x * x * x)));
	}
}

cudaError_t GELU_CUDA(const Tensor *input, Tensor *output)
{
	size_t n = input->size;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1)/threads;

	GELU_Kernel<<<blocks, threads>>>(input->data, output->data, n);

	return cudaGetLastError();
}

__global__ void GELU_Backward_Kernel(const float *input, const float *grad_output, float *grad_input, size_t n)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
	{
		float x = input[i];
		float t = tanhf(GELU_A * (x + GELU_B * x * x * x));

		grad_input[i] = grad_output[i] * ((1 + t)/2 + x/2 * (1 - t*t) * GELU_A * (1 + 3 * GELU_B * x * x));
	}
}

cudaError_t GELU_Backward_CUDA(const Tensor *input, const Tensor *grad_output, Tensor *grad_input)
{
	size_t n = input->size;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1)/threads;

	GELU_Backward_Kernel<<<blocks, threads>>>(input->data, grad_output->data, grad_input->data, n);

	return cudaGetLastError();
}

__global__ void LayerNorm_Normalize_Kernel(const float *input, float *output, float epsilon, size_t num_vectors, size_t dim)
{
	__shared__ float temp[8][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
	
	size_t row = (size_t)blockIdx.x * blockDim.y + ty;
	
	size_t offset = row * dim;

	// mean calculation
	float mean = 0.0f;
	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			mean += input[offset + i];
	}

	temp[ty][tx] = mean;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	mean = temp[ty][0] / dim;
	__syncthreads();

	// variance calculation
	float variance = 0.0f;
	float difference;

	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			difference = input[offset + i] - mean;
			variance += difference * difference;
		}
	}

	temp[ty][tx] = variance;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	variance = temp[ty][0] / dim;

	__syncthreads();

	float inv_stdev = 1.0f / sqrtf(variance + epsilon);

	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			output[offset + i] = (input[offset + i] - mean) * inv_stdev;
	}
}

cudaError_t LayerNorm_Normalize_CUDA(const Tensor *input, Tensor *output, float epsilon)
{
	size_t dim = input->shape[input->rank - 1];
	size_t num_vectors = input->size / dim;

	dim3 threads = dim3(32, 8);
	int blocks = (num_vectors + threads.y - 1) / threads.y;

	LayerNorm_Normalize_Kernel<<<blocks, threads>>>(input->data, output->data, epsilon, num_vectors, dim);

	return cudaGetLastError();
}

__global__ void Cross_Entropy_Forward_Kernel(float *logits, const Token *targets, float *loss, size_t num_targets, size_t dim)
{
	__shared__ float temp[8][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

	size_t row = (size_t)blockIdx.x * blockDim.y + ty;

	size_t offset = row * dim;

	// max calculation
	float max = -INFINITY;

	if(row < num_targets)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			if(logits[offset + i] > max)
				max = logits[offset + i];
		}
	}

	temp[ty][tx] = max;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride && temp[ty][tx] < temp[ty][tx + stride])
			temp[ty][tx] = temp[ty][tx + stride];

		__syncthreads();
	}

	max = temp[ty][0];

	__syncthreads();

	// loss calculation
	float sum = 0.0f;

	if(row < num_targets)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			sum += expf(logits[offset + i] - max);
		}
	}

	temp[ty][tx] = sum;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];

		__syncthreads();
	}

	if(tx == 0 && row < num_targets)
	{
		sum = temp[ty][0];
		
		float target = logits[offset + targets[row]];
		float token_loss = logf(sum) + (max - target);

		atomicAdd(loss, token_loss / num_targets);
	}
}

cudaError_t Cross_Entropy_Forward_CUDA(const Tensor *logits, const Token *targets, size_t num_targets, float *loss)
{
	size_t dim = logits->shape[logits->rank - 1];

	cudaError_t result = cudaMemset(loss, 0, sizeof(float));
	if(result != cudaSuccess)
		return result;

	dim3 threads(32, 8);
	int blocks = (num_targets + threads.y - 1) / threads.y;

	Cross_Entropy_Forward_Kernel<<<blocks, threads>>>(logits->data, targets, loss, num_targets, dim);

	return cudaGetLastError();
}

__global__ void Cross_Entropy_Backward_Kernel(float *grad_logits, const Token *targets, size_t num_targets, size_t n, size_t dim)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
	{
		size_t row = i / dim;
		size_t col = i % dim;

		if(col == targets[row])
			grad_logits[i] -= 1.0f;

		grad_logits[i] /= num_targets;
	}
}


cudaError_t Cross_Entropy_Backward_CUDA(const Tensor *logits, const Token *targets, size_t num_targets, Tensor *grad_logits)
{
	cudaError_t result = SoftMax_CUDA(logits, grad_logits);
	if(result != cudaSuccess)
		return result;

	size_t dim = logits->shape[logits->rank - 1];
	size_t n = num_targets * dim;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1) / threads;

	Cross_Entropy_Backward_Kernel<<<blocks, threads>>>(grad_logits->data, targets, num_targets, n, dim);

	return cudaGetLastError();
}

// Linear Layer
cudaError_t Linear_Init_CUDA(Linear *layer, size_t in_features, size_t out_features)
{
	cudaError_t result = Parameter_Init_CUDA(&layer->weights, in_features, out_features);
	if(result != cudaSuccess)
	{
		return result;
	}

	result = Parameter_Init_CUDA(&layer->bias, 1, out_features);
	if(result != cudaSuccess)
	{
		Parameter_Free_CUDA(&layer->weights);
		return result;
	}

	float limit = sqrtf(6.0f / (in_features + out_features));

	result = Parameter_Randomize_CUDA(&layer->weights, -limit, limit);

	if(result != cudaSuccess)
		Linear_Free_CUDA(layer);

	return result;
}

__global__ void Linear_Forward_Bias_Kernel(float *output, const float *bias, size_t n, size_t out_features)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n)
		output[i] += bias[i % out_features];
}

cudaError_t Linear_Forward_CUDA(const Linear *layer, const Tensor *input, Tensor *output)
{
	size_t in_features = layer->weights.rows;
	size_t out_features = layer->weights.cols;
	size_t n = input->size / in_features;

	Matrix X = {input->data, n, in_features, in_features};
	Matrix W = {layer->weights.value, in_features, out_features, out_features};

	Matrix Y = {output->data, n, out_features, out_features};
	
	cudaError_t result = Matrix_Multiply_CUDA(&X, &W, &Y, 16, 0, 0, 0);
	if(result != cudaSuccess)
		return result;
	
	size_t elms = n * out_features;
	
	int threads = CUDA_N_THREADS;
	int blocks = (elms + threads - 1)/threads;

	Linear_Forward_Bias_Kernel<<<blocks, threads>>>(output->data, layer->bias.value, elms, out_features);
	
	return cudaGetLastError();
}

__global__ void Linear_Backward_Bias_Kernel(const float *grad_output, float *grad_bias, size_t n, size_t out_features)
{
	__shared__ float temp[8][32];
	
	size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    
	if (col < out_features)
    {
		for(size_t row = threadIdx.y; row < n; row += blockDim.y)
            sum += grad_output[row * out_features + col];    
	}

	temp[threadIdx.y][threadIdx.x] = sum;	
	
	__syncthreads();
	
	for(int offset = blockDim.y / 2; offset > 0; offset /= 2)
	{
		if (threadIdx.y < offset)
			temp[threadIdx.y][threadIdx.x] += temp[threadIdx.y + offset][threadIdx.x];
	
		__syncthreads();
	}

	if (threadIdx.y == 0 && col < out_features)
        grad_bias[col] += temp[0][threadIdx.x];
}

cudaError_t Linear_Backward_CUDA(Linear *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input)
{
	size_t in_features = layer->weights.rows;
	size_t out_features = layer->weights.cols;
	size_t n = input->size / in_features;

	Matrix X = {input->data, n, in_features, in_features};
	Matrix W = {layer->weights.value, in_features, out_features, out_features};
	
	Matrix dX = {grad_input->data, n, in_features, in_features};
	Matrix dY = {grad_output->data, n, out_features, out_features};
	Matrix dW = {layer->weights.gradient, in_features, out_features, out_features};

	cudaError_t result = Matrix_Multiply_CUDA(&dY, &W, &dX, 16, 0, 1, 0);
	if(result != cudaSuccess)
		return result;
	
	result = Matrix_Multiply_CUDA(&X, &dY, &dW, 16, 1, 0, 1);
	if(result != cudaSuccess)
		return result;

	dim3 threads(32, 8);
    int blocks = (out_features + threads.x - 1) / threads.x;

    Linear_Backward_Bias_Kernel<<<blocks, threads>>>(grad_output->data, layer->bias.gradient, n, out_features);

	return cudaGetLastError();
}

cudaError_t Linear_Free_CUDA(Linear *layer)
{
	cudaError_t result1 = Parameter_Free_CUDA(&layer->weights);
	cudaError_t result2 = Parameter_Free_CUDA(&layer->bias);
	if(result1 != cudaSuccess) 
		return result1;
	
	return result2;
}

// Embedding Layer
cudaError_t Embedding_Init_CUDA(Embedding *layer, size_t vocab_size, size_t embedding_dim)
{
	cudaError_t result = Parameter_Init_CUDA(&layer->embeddings, vocab_size, embedding_dim);
	if(result != cudaSuccess)
		return result;

	result = Parameter_Randomize_CUDA(&layer->embeddings, -0.2, 0.2);
	if(result != cudaSuccess)
		Parameter_Free_CUDA(&layer->embeddings);
	
	return result;
}

__global__ void Embedding_Forward_Kernel(const float *embeddings, const Token *token_ids, size_t num_tokens, size_t dim, float *output)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if(i < num_tokens * dim)
	{
		size_t token_idx = i / dim;
		size_t dim_idx = i % dim;

		Token token = token_ids[token_idx];

		output[i] = embeddings[token * dim + dim_idx];
	}
}

cudaError_t Embedding_Forward_CUDA(const Embedding *layer, const Token *token_ids, size_t num_tokens, Tensor *output)
{
	size_t dim = layer->embeddings.cols;
	size_t n = num_tokens * dim;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1) / threads;

	Embedding_Forward_Kernel<<<blocks, threads>>>(layer->embeddings.value, token_ids, num_tokens, dim, output->data);

	return cudaGetLastError();
}

__global__ void Embedding_Backward_Kernel(float *gradient, const Token *token_ids, size_t num_tokens, size_t dim, const float *grad_output)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	
	if(i < num_tokens * dim)
	{
		size_t token_idx = i / dim;
		size_t dim_idx = i % dim;

		Token token = token_ids[token_idx];

		atomicAdd(gradient + (token * dim + dim_idx), grad_output[i]);
	}
}

cudaError_t Embedding_Backward_CUDA(Embedding *layer, const Token *token_ids, size_t num_tokens, const Tensor *grad_output)
{
	size_t dim = layer->embeddings.cols;
	size_t n = num_tokens * dim;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1) / threads;

	Embedding_Backward_Kernel<<<blocks, threads>>>(layer->embeddings.gradient, token_ids, num_tokens, dim, grad_output->data);
	
	return cudaGetLastError();
}

cudaError_t Embedding_Free_CUDA(Embedding *layer)
{
	return Parameter_Free_CUDA(&layer->embeddings);	
}



// Layer Normalization
cudaError_t LayerNorm_Init_CUDA(LayerNorm *layer, size_t normalized_dim, float epsilon)
{
	layer->gamma = {};
	layer->beta = {};
	layer->epsilon = epsilon;
	
	cudaError_t result = Parameter_Init_CUDA(&layer->gamma, 1, normalized_dim);
	if(result != cudaSuccess)
		goto fail;
	result = Parameter_Init_CUDA(&layer->beta, 1, normalized_dim);
	
	if(result != cudaSuccess)
		goto fail;
	
	result = Parameter_Fill_CUDA(&layer->gamma, 1.0f);
	if(result != cudaSuccess)
		goto fail;
	
	return cudaSuccess;

fail:
	LayerNorm_Free_CUDA(layer);
	return result;
}

__global__ void LayerNorm_Forward_Kernel(const float *gamma, const float *beta, float *output, size_t dim, size_t num_vectors)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	size_t j = i % dim;

	if(i < dim * num_vectors)
		output[i] = output[i] * gamma[j] + beta[j];
}

cudaError_t LayerNorm_Forward_CUDA(const LayerNorm *layer, const Tensor *input, Tensor *output)
{
	cudaError_t result = LayerNorm_Normalize_CUDA(input, output, layer->epsilon);
	if(result != cudaSuccess)
		return result;

	size_t dim = layer->gamma.cols;
	size_t num_vectors = input->size / dim;

	int threads = CUDA_N_THREADS;
	int blocks = (input->size + threads - 1) / threads;

	LayerNorm_Forward_Kernel<<<blocks, threads>>>(layer->gamma.value, layer->beta.value, output->data, dim, num_vectors);

	return cudaGetLastError();
}

__global__ void LayerNorm_Backward_Kernel(float *gamma_grad, const float *gamma_value, float *beta_grad, const float *input, const float *grad_output, float *grad_input, size_t dim, size_t num_vectors, float epsilon)
{
	__shared__ float temp[8][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
	
	size_t row = (size_t)blockIdx.x * blockDim.y + ty;
	
	size_t offset = row * dim;

	// mean calculation
	float mean = 0.0f;
	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
			mean += input[offset + i];
	}

	temp[ty][tx] = mean;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	mean = temp[ty][0] / dim;
	__syncthreads();

	// variance calculation
	float variance = 0.0f;
	float difference;

	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			difference = input[offset + i] - mean;
			variance += difference * difference;
		}
	}

	temp[ty][tx] = variance;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}

	variance = temp[ty][0] / dim;

	__syncthreads();

	float inv_stdev = 1.0f / sqrtf(variance + epsilon);
	float sum_q = 0.0f;
	float sum_q_x_hat = 0.0f;

	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			float x_hat = (input[offset + i] - mean) * inv_stdev;
			
			float g = grad_output[offset + i];
			float q = g * gamma_value[i];

			atomicAdd(gamma_grad + i, g * x_hat);
			atomicAdd(beta_grad + i, g);

			sum_q += q;
			sum_q_x_hat += q * x_hat;
		}
	}
	
	temp[ty][tx] = sum_q;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}
	
	sum_q = temp[ty][0];

	__syncthreads();

	temp[ty][tx] = sum_q_x_hat;

	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
	{
		if(tx < stride)
			temp[ty][tx] += temp[ty][tx + stride];
		
		__syncthreads();
	}
	
	sum_q_x_hat = temp[ty][0];

	__syncthreads();
	
	if(row < num_vectors)
	{
		for(size_t i = tx; i < dim; i += blockDim.x)
		{
			float x_hat = (input[offset + i] - mean) * inv_stdev;
			float q = grad_output[offset + i] * gamma_value[i];

			grad_input[offset + i] = inv_stdev * (q - sum_q / dim - x_hat * sum_q_x_hat / dim);
		}
	}
}

cudaError_t LayerNorm_Backward_CUDA(LayerNorm *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input)
{
	size_t dim = input->shape[input->rank - 1];
	size_t num_vectors = input->size / dim;

	dim3 threads(32, 8);
	int blocks = (num_vectors + threads.y - 1) / threads.y;
	
	LayerNorm_Backward_Kernel<<<blocks, threads>>>(layer->gamma.gradient, layer->gamma.value, layer->beta.gradient, input->data, grad_output->data, grad_input->data, dim, num_vectors, layer->epsilon);

	return cudaGetLastError();
}

cudaError_t LayerNorm_Free_CUDA(LayerNorm *layer)
{
	cudaError_t result1 = Parameter_Free_CUDA(&layer->gamma);
	cudaError_t result2 = Parameter_Free_CUDA(&layer->beta);
	if(result1 != cudaSuccess) 
		return result1;
	
	return result2;
}

// Residual Connections
cudaError_t Residual_Add_CUDA(const Tensor *input, const Tensor *layer_output, Tensor *output)
{
	return Tensor_Add_CUDA(input, layer_output, output);	
}

cudaError_t Residual_Backward_CUDA(const Tensor *grad_output, Tensor *grad_input, Tensor *grad_layer_output)
{
	cudaError_t result = Tensor_Copy_CUDA(grad_layer_output, grad_output);
	if(result != cudaSuccess)
		return result;

	return Tensor_Copy_CUDA(grad_input, grad_output);
}

cudaError_t FeedForward_Init_CUDA(FeedForward *layer, size_t embedding_dim, size_t feedforward_dim)
{
	cudaError_t result = Linear_Init_CUDA(&layer->first_layer, embedding_dim, feedforward_dim);
	if(result != cudaSuccess)
		return result;
	
	result = Linear_Init_CUDA(&layer->second_layer, feedforward_dim, embedding_dim);
	if(result != cudaSuccess)
		Linear_Free_CUDA(&layer->first_layer);
	
	return result;
}

cudaError_t FeedForward_Forward_CUDA(const FeedForward *layer, const Tensor *input, Tensor *hidden, Tensor *activated, Tensor *output)
{
	cudaError_t result = Linear_Forward_CUDA(&layer->first_layer, input, hidden);	
	if(result != cudaSuccess)
		return result;

	result = GELU_CUDA(hidden, activated);
	if(result != cudaSuccess)
		return result;
	
	return Linear_Forward_CUDA(&layer->second_layer, activated, output);
}

cudaError_t FeedForward_Backward_CUDA(FeedForward *layer, const Tensor *input, const Tensor *hidden, const Tensor *activated, const Tensor *grad_output, Tensor *grad_activated, Tensor *grad_hidden, Tensor *grad_input)
{
	cudaError_t result = Linear_Backward_CUDA(&layer->second_layer, activated, grad_output, grad_activated);
	if(result != cudaSuccess)
		return result;

	result = GELU_Backward_CUDA(hidden, grad_activated, grad_hidden);
	if(result != cudaSuccess)
		return result;
	
	return Linear_Backward_CUDA(&layer->first_layer, input, grad_hidden, grad_input);
}

cudaError_t FeedForward_Free_CUDA(FeedForward *layer)
{
	cudaError_t result1 = Linear_Free_CUDA(&layer->first_layer);
	cudaError_t result2 = Linear_Free_CUDA(&layer->second_layer);
	if(result1 != cudaSuccess)
		return result1;

	return result2;
}
