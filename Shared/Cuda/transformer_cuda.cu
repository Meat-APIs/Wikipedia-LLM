#include <cuda_runtime.h>
#include <math.h>
#include <stdlib.h>

#include "cuda_common.h"
#include "transformer_cuda.h"
#include "matrix_cuda.h"
#include "tensor_cuda.h"
#include "neural_cuda.h"

static Matrix Attention_Head_View(const Tensor *tensor, size_t batch, size_t head, size_t num_heads)
{
	size_t T = tensor->shape[1];
	size_t D = tensor->shape[2];
	size_t K = D / num_heads;

	Matrix view = {tensor->data + batch * T * D + head * K, T, K, D};

	return view;
}

static Matrix Attention_Probability_View(const Tensor *tensor, size_t batch, size_t head)
{
	size_t H = tensor->shape[1];
	size_t T = tensor->shape[2];

	Matrix view = {tensor->data + (batch * H + head) * T * T, T, T, T};

	return view;
}

__global__ static void Attention_Causal_Mask_Kernel(float *data, size_t rows, size_t cols, size_t row_stride)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (i < rows * cols)
	{
		size_t row = i / cols;
		size_t col = i % cols;

		if (col > row)
			data[row * row_stride + col] = -INFINITY;
	}
}

static cudaError_t Attention_Causal_Mask_CUDA(Matrix *scores)
{
	size_t n = scores->rows * scores->cols;

	int threads = CUDA_N_THREADS;
	int blocks = (n + threads - 1) / threads;

	Attention_Causal_Mask_Kernel<<<blocks, threads>>>(scores->data, scores->rows, scores->cols, scores->row_stride);

	return cudaGetLastError();
}

cudaError_t Attention_Init_CUDA(Attention *layer, size_t embedding_dim, size_t num_heads)
{
	if(num_heads == 0 || embedding_dim == 0 || embedding_dim % num_heads != 0)
		return cudaErrorInvalidValue;
	
	*layer = (Attention){0};

	layer->num_heads = num_heads;

	cudaError_t result = Linear_Init_CUDA(&layer->query, embedding_dim, embedding_dim);
	if(result != cudaSuccess)
	{
		Attention_Free_CUDA(layer);
		return result;
	}

	result = Linear_Init_CUDA(&layer->key, embedding_dim, embedding_dim);
	if(result != cudaSuccess)
	{
		Attention_Free_CUDA(layer);
		return result;
	}

	result = Linear_Init_CUDA(&layer->value, embedding_dim, embedding_dim);
	if(result != cudaSuccess)
	{
		Attention_Free_CUDA(layer);
		return result;
	}

	result = Linear_Init_CUDA(&layer->output, embedding_dim, embedding_dim);
	if(result != cudaSuccess)
	{
		Attention_Free_CUDA(layer);
		return result;
	}

	return cudaSuccess;
}

cudaError_t Attention_Forward_CUDA(const Attention *layer, const Tensor *input, Tensor *output, AttentionCache *cache)
{
	size_t B = input->shape[0];
	size_t T = input->shape[1];
	size_t D = input->shape[2];
	size_t H = layer->num_heads;
	size_t K = D / H;

	float scale = 1.0f / sqrtf((float)K);

	cudaError_t result = Linear_Forward_CUDA(&layer->query, input, cache->query);
	if (result != cudaSuccess)
		return result;
	
	result = Linear_Forward_CUDA(&layer->key, input, cache->key);
	if (result != cudaSuccess)
		return result;

	result = Linear_Forward_CUDA(&layer->value, input, cache->value);
	if (result != cudaSuccess)
		return result;

	for(size_t batch_num = 0; batch_num < B; batch_num++)
	{
		for(size_t head_num = 0; head_num < H; head_num++)
		{
			Matrix query = Attention_Head_View(cache->query, batch_num, head_num, H);
			Matrix key = Attention_Head_View(cache->key, batch_num, head_num, H);
			Matrix value = Attention_Head_View(cache->value, batch_num, head_num, H);
			Matrix context = Attention_Head_View(cache->context, batch_num, head_num, H);

			Matrix score = Attention_Probability_View(cache->probabilities, batch_num, head_num);

			// Compute S = Q * K^T
			result = Matrix_Multiply_CUDA(&query, &key, &score, 16, 0, 1, 0);
			if (result != cudaSuccess)
				return result;

			// Scale and mask scores
			result = Matrix_Scale_CUDA(&score, scale);
			if (result != cudaSuccess)
				return result;
			
			result = Attention_Causal_Mask_CUDA(&score);
			if (result != cudaSuccess)
				return result;

			// Softmax
			Tensor score_tensor = Matrix_Tensor_View(&score);

			result = SoftMax_CUDA(&score_tensor, &score_tensor);
			if (result != cudaSuccess)
				return result;

			// Compute C = P * V
			result = Matrix_Multiply_CUDA(&score, &value, &context, 16, 0, 0, 0);
			if (result != cudaSuccess)
				return result;
		}
	}

	// Output projection
	return Linear_Forward_CUDA(&layer->output, cache->context, output);
}

cudaError_t Attention_Backward_CUDA(Attention *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const AttentionCache *cache)
{
	size_t B = input->shape[0];
	size_t T = input->shape[1];
	size_t D = input->shape[2];
	size_t H = layer->num_heads;
	size_t K = D / H;

	float scale = 1.0f / sqrt((float)K);

	size_t shape[4] = {B, T, D, 0};
	size_t strides[4] = {T * D, D, 1, 0};

	Tensor grad_context = {0}, grad_query = {0}, grad_key = {0}, grad_value = {0}, grad_input_query = {0}, grad_input_key = {0}, grad_input_value = {0};
	Matrix dP = {0}, dS = {0};

	cudaError_t result = Tensor_Init_CUDA(&grad_context, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_query, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_key, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_value, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_input_query, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_input_key, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Tensor_Init_CUDA(&grad_input_value, shape, strides);
	if (result != cudaSuccess)
		goto cleanup;

	result = Matrix_Init_CUDA(&dP, T, T);
	if (result != cudaSuccess)
		goto cleanup;

	result = Matrix_Init_CUDA(&dS, T, T);
	if (result != cudaSuccess)
		goto cleanup;


	Linear_Backward_CUDA(&layer->output, cache->context, grad_output, &grad_context);

	for(size_t batch_num = 0; batch_num < B; batch_num++)
	{
		for(size_t head_num = 0; head_num < H; head_num++)
		{
			Matrix query = Attention_Head_View(cache->query, batch_num, head_num, H);
			Matrix key = Attention_Head_View(cache->key, batch_num, head_num, H);
			Matrix value = Attention_Head_View(cache->value, batch_num, head_num, H);
			Matrix probabilities = Attention_Probability_View(cache->probabilities, batch_num, head_num);

			Matrix dC = Attention_Head_View(&grad_context, batch_num, head_num, H);
			Matrix dQ = Attention_Head_View(&grad_query, batch_num, head_num, H);
			Matrix dK = Attention_Head_View(&grad_key, batch_num, head_num, H);
			Matrix dV = Attention_Head_View(&grad_value, batch_num, head_num, H);

			// Compute dV = P^T * dC and dP = dC * V^T
			Matrix_Multiply_CUDA(&probabilities, &dC, &dV, 16, 1, 0, 0);
			Matrix_Multiply_CUDA(&dC, &value, &dP, 16, 0, 1, 0);

			// Softmax backward
			Tensor prob_tensor = Matrix_Tensor_View(&probabilities);
			Tensor dP_tensor = Matrix_Tensor_View(&dP);
			Tensor dS_tensor = Matrix_Tensor_View(&dS);
			SoftMax_Backward_CUDA(&prob_tensor, &dP_tensor, &dS_tensor);

			// Scale
			Matrix_Scale_CUDA(&dS, scale);

			// Compute dQ = dS * K and dK = dS^T * Q
			Matrix_Multiply_CUDA(&dS, &key, &dQ, 16, 0, 0, 0);
			Matrix_Multiply_CUDA(&dS, &query, &dK, 16, 1, 0, 0);
		}
	}
	// Linear backward
	Linear_Backward_CUDA(&layer->query, input, &grad_query, &grad_input_query);
	Linear_Backward_CUDA(&layer->key, input, &grad_key, &grad_input_key);
	Linear_Backward_CUDA(&layer->value, input, &grad_value, &grad_input_value);

	// Sum gradients from linear backward
	Tensor_Add_CUDA(&grad_input_query, &grad_input_key, &grad_context);
	Tensor_Add_CUDA(&grad_context, &grad_input_value, grad_input);

cleanup:
	Tensor_Free_CUDA(&grad_context);
	Tensor_Free_CUDA(&grad_query);
	Tensor_Free_CUDA(&grad_key);
	Tensor_Free_CUDA(&grad_value);
	Tensor_Free_CUDA(&grad_input_query);
	Tensor_Free_CUDA(&grad_input_key);
	Tensor_Free_CUDA(&grad_input_value);

	Matrix_Free_CUDA(&dP);
	Matrix_Free_CUDA(&dS);

	return cudaSuccess;
}

cudaError_t Attention_Free_CUDA(Attention *layer)
{
	if(layer == NULL)
		return cudaErrorInvalidValue;

	cudaError_t result = cudaSuccess;
	cudaError_t err;

	err = Linear_Free_CUDA(&layer->query);
	if(result == cudaSuccess && err != cudaSuccess)
		result = err;

	err = Linear_Free_CUDA(&layer->key);
	if(result == cudaSuccess && err != cudaSuccess)
		result = err;

	err = Linear_Free_CUDA(&layer->value);
	if(result == cudaSuccess && err != cudaSuccess)
		result = err;

	err = Linear_Free_CUDA(&layer->output);
	if(result == cudaSuccess && err != cudaSuccess)
		result = err;

	return result;
}

cudaError_t AttentionCache_Init_CUDA(AttentionCache *cache, size_t batch_size, size_t seq_len, size_t embedding_dim, size_t num_heads)
{
	*cache = (AttentionCache){0};

	size_t shape[4] = {batch_size, seq_len, embedding_dim, 0};
	size_t strides[4] = {seq_len * embedding_dim, embedding_dim, 1, 0};

	size_t prob_shape[4] = {batch_size, num_heads, seq_len, seq_len};
	size_t prob_strides[4] = {num_heads * seq_len * seq_len, seq_len * seq_len, seq_len, 1};


	cache->query = (Tensor *)calloc(1, sizeof(Tensor));
	cache->key = (Tensor *)calloc(1, sizeof(Tensor));
	cache->value = (Tensor *)calloc(1, sizeof(Tensor));
	cache->context = (Tensor *)calloc(1, sizeof(Tensor));
	cache->probabilities = (Tensor *)calloc(1, sizeof(Tensor));

	if(!cache->query || !cache->key || !cache->value || !cache->context || !cache->probabilities)
	{
		AttentionCache_Free_CUDA(cache);
		return cudaErrorMemoryAllocation;
	}

	cudaError_t result = Tensor_Init_CUDA(cache->query, shape, strides);
	if(result != cudaSuccess)
		goto fail;
	
	result = Tensor_Init_CUDA(cache->key, shape, strides);
	if(result != cudaSuccess)
		goto fail;

	result = Tensor_Init_CUDA(cache->value, shape, strides);
	if(result != cudaSuccess)
		goto fail;

	result = Tensor_Init_CUDA(cache->context, shape, strides);
	if(result != cudaSuccess)
		goto fail;
	
	result = Tensor_Init_CUDA(cache->probabilities, prob_shape, prob_strides);
	if(result != cudaSuccess)
		goto fail;
	
	return result;

fail:
	AttentionCache_Free_CUDA(cache);
	return result;
}

cudaError_t AttentionCache_Free_CUDA(AttentionCache *cache)
{
	cudaError_t result = cudaSuccess;
	cudaError_t err;

	Tensor **tensors[] = {
		&cache->query,
		&cache->key,
		&cache->value,
		&cache->context,
		&cache->probabilities
	};

	for(size_t i = 0; i < 5; i++)
	{
		Tensor *tensor = *tensors[i];

		if(tensor != NULL)
		{
			err = Tensor_Free_CUDA(tensor);

			if(err != cudaSuccess)
			{
				if(result == cudaSuccess)
					result = err;

				continue;
			}

			free(tensor);
			*tensors[i] = NULL;
		}
	}

	return result;
}

cudaError_t TransformerBlock_Init_CUDA(TransformerBlock *block, size_t embedding_dim, size_t num_heads, size_t feedforward_dim)
{
	cudaError_t result = LayerNorm_Init_CUDA(&block->attention_norm, embedding_dim, 1e-5f);
	if(result != cudaSuccess)
		return result;

	result = Attention_Init_CUDA(&block->attention, embedding_dim, num_heads);
	if(result != cudaSuccess)
	{
		LayerNorm_Free_CUDA(&block->attention_norm);
		return result;
	}
	result = LayerNorm_Init_CUDA(&block->feedforward_norm, embedding_dim, 1e-5f);
	if(result != cudaSuccess)
	{
		Attention_Free_CUDA(&block->attention);
		LayerNorm_Free_CUDA(&block->attention_norm);
		return result;
	}
	
	result = FeedForward_Init_CUDA(&block->feedforward, embedding_dim, feedforward_dim);	
	if(result != cudaSuccess)
	{
		LayerNorm_Free_CUDA(&block->feedforward_norm);
		Attention_Free_CUDA(&block->attention);
		LayerNorm_Free_CUDA(&block->attention_norm);
	}
	
	return result;
}

cudaError_t TransformerBlock_Forward_CUDA(const TransformerBlock *block, const Tensor *input, Tensor *output, TransformerBlockCache *cache)
{
    LayerNorm_Forward_CUDA(&block->attention_norm, input, cache->attention_normalized);
    Attention_Forward_CUDA(&block->attention, cache->attention_normalized, cache->attention_output, &cache->attention);
    Residual_Add_CUDA(input, cache->attention_output, cache->attention_residual);

    LayerNorm_Forward_CUDA(&block->feedforward_norm, cache->attention_residual, cache->feedforward_normalized);
    FeedForward_Forward_CUDA(&block->feedforward, cache->feedforward_normalized, cache->feedforward_hidden, cache->feedforward_activated, cache->feedforward_output);
    Residual_Add_CUDA(cache->attention_residual, cache->feedforward_output, output);

	return cudaSuccess;
}

cudaError_t TransformerBlock_Backward_CUDA(TransformerBlock *block, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const TransformerBlockCache *cache)
{
	Tensor grad_attention_residual = {0}, grad_feedforward_output = {0}, grad_feedforward_normalized = {0}, grad_feedforward_residual = {0},
		   grad_feedforward_activated = {0}, grad_feedforward_hidden = {0}, grad_attention_normalized = {0}, grad_attention_input = {0};
	
	Tensor_Init_CUDA(&grad_attention_residual, input->shape, input->strides);
	Tensor_Init_CUDA(&grad_feedforward_output, input->shape, input->strides);
	Tensor_Init_CUDA(&grad_feedforward_normalized, input->shape, input->strides);
	Tensor_Init_CUDA(&grad_feedforward_residual, input->shape, input->strides);
	Tensor_Init_CUDA(&grad_feedforward_activated, cache->feedforward_activated->shape, cache->feedforward_activated->strides);
	Tensor_Init_CUDA(&grad_feedforward_hidden, cache->feedforward_hidden->shape, cache->feedforward_hidden->strides);
	Tensor_Init_CUDA(&grad_attention_normalized, input->shape, input->strides);
	Tensor_Init_CUDA(&grad_attention_input, input->shape, input->strides);

	Residual_Backward_CUDA(grad_output, &grad_attention_residual, &grad_feedforward_output);
    FeedForward_Backward_CUDA(
		&block->feedforward, 
		cache->feedforward_normalized, 
		cache->feedforward_hidden, 
		cache->feedforward_activated,
		&grad_feedforward_output, 
		&grad_feedforward_activated,
		&grad_feedforward_hidden,
		&grad_feedforward_normalized
	);
    LayerNorm_Backward_CUDA(&block->feedforward_norm, cache->attention_residual, &grad_feedforward_normalized, &grad_feedforward_residual);

	Tensor_Add_CUDA(&grad_attention_residual, &grad_feedforward_residual, &grad_attention_residual);

    Attention_Backward_CUDA(&block->attention, cache->attention_normalized, &grad_attention_residual, &grad_attention_normalized, &cache->attention);
    LayerNorm_Backward_CUDA(&block->attention_norm, input, &grad_attention_normalized, &grad_attention_input);

	Tensor_Add_CUDA(&grad_attention_residual, &grad_attention_input, grad_input);

    Tensor_Free_CUDA(&grad_attention_residual);
    Tensor_Free_CUDA(&grad_feedforward_output);
    Tensor_Free_CUDA(&grad_feedforward_normalized);
    Tensor_Free_CUDA(&grad_feedforward_residual);
    Tensor_Free_CUDA(&grad_feedforward_activated);
    Tensor_Free_CUDA(&grad_feedforward_hidden);
    Tensor_Free_CUDA(&grad_attention_normalized);
    Tensor_Free_CUDA(&grad_attention_input);

	return cudaSuccess;
}

cudaError_t TransformerBlock_Free_CUDA(TransformerBlock *block)
{
	cudaError_t result = cudaSuccess;
	cudaError_t err;

	err = FeedForward_Free_CUDA(&block->feedforward);
	if (err != cudaSuccess && result == cudaSuccess)
		result = err;

	err = LayerNorm_Free_CUDA(&block->feedforward_norm);
	if (err != cudaSuccess && result == cudaSuccess)
		result = err;

	err = Attention_Free_CUDA(&block->attention);
	if (err != cudaSuccess && result == cudaSuccess)
		result = err;

	err = LayerNorm_Free_CUDA(&block->attention_norm);
	if (err != cudaSuccess && result == cudaSuccess)
		result = err;

	return result;
}

cudaError_t TransformerBlockCache_Init_CUDA(TransformerBlockCache *cache, size_t batch_size, size_t sequence_length, size_t embedding_dim, size_t num_heads, size_t feedforward_dim)
{
	size_t shape[4] = {batch_size, sequence_length, embedding_dim, 0};
	size_t strides[4] = {sequence_length * embedding_dim, embedding_dim, 1, 0};

	size_t hidden_shape[4] = {batch_size, sequence_length, feedforward_dim, 0};
	size_t hidden_strides[4] = {sequence_length * feedforward_dim, feedforward_dim, 1, 0};

	cache->attention_normalized = (Tensor *)calloc(1, sizeof(Tensor));
	cache->attention_output = (Tensor *)calloc(1, sizeof(Tensor));
	cache->attention_residual = (Tensor *)calloc(1, sizeof(Tensor));
	cache->feedforward_normalized = (Tensor *)calloc(1, sizeof(Tensor));
	cache->feedforward_hidden = (Tensor *)calloc(1, sizeof(Tensor));
	cache->feedforward_activated = (Tensor *)calloc(1, sizeof(Tensor));
	cache->feedforward_output = (Tensor *)calloc(1, sizeof(Tensor));
	cache->output = (Tensor *)calloc(1, sizeof(Tensor));

	Tensor_Init_CUDA(cache->attention_normalized, shape, strides);
	Tensor_Init_CUDA(cache->attention_output, shape, strides);
	Tensor_Init_CUDA(cache->attention_residual, shape, strides);
	Tensor_Init_CUDA(cache->feedforward_normalized, shape, strides);
	Tensor_Init_CUDA(cache->feedforward_hidden, hidden_shape, hidden_strides);
	Tensor_Init_CUDA(cache->feedforward_activated, hidden_shape, hidden_strides);
	Tensor_Init_CUDA(cache->feedforward_output, shape, strides);
	Tensor_Init_CUDA(cache->output, shape, strides);

	AttentionCache_Init_CUDA(&cache->attention, batch_size, sequence_length, embedding_dim, num_heads);
	
	return cudaSuccess;
}

cudaError_t TransformerBlockCache_Free_CUDA(TransformerBlockCache *cache)
{
	Tensor **tensors[] = {
        &cache->attention_normalized,
        &cache->attention_output,
        &cache->attention_residual,
        &cache->feedforward_normalized,
        &cache->feedforward_hidden,
        &cache->feedforward_activated,
        &cache->feedforward_output,
        &cache->output
    };

    for(size_t i = 0; i < 8; i++)
    {
        if(*tensors[i] != NULL)
        {
            Tensor_Free_CUDA(*tensors[i]);
            free(*tensors[i]);
            *tensors[i] = NULL;
        }
    }

    AttentionCache_Free_CUDA(&cache->attention);

    return cudaSuccess;
}

