#include "transformer.h"
#include "neural.h"
#include "matrix.h"

#include <math.h>
#include <string.h>

static Matrix *Attention_Extract_Head(const Tensor *tensor, size_t batch, size_t head, size_t num_heads)
{
	size_t seq_len = tensor->shape[1];	
	size_t embedding_dim = tensor->shape[2];
	size_t head_cols = embedding_dim / num_heads;
	
	Matrix *output = Matrix_Create(seq_len, head_cols);

	for(size_t i = 0; i < seq_len; i++) 
    {
        size_t offset = batch * seq_len * embedding_dim + head * head_cols + i * embedding_dim;
		memcpy(output->data + i * head_cols, tensor->data + offset, head_cols * sizeof(float));
	}

	return output;
}

static void Attention_Insert_Head(Tensor *tensor, Matrix *matrix, size_t batch, size_t head, size_t num_heads)
{
	size_t seq_len = tensor->shape[1];	
	size_t embedding_dim = tensor->shape[2];
	size_t head_cols = embedding_dim / num_heads;
	
	for(size_t i = 0; i < seq_len; i++) 
    {
		size_t offset = batch * seq_len * embedding_dim + head * head_cols + i * embedding_dim;
		memcpy(tensor->data + offset, matrix->data + i * matrix->row_stride, head_cols * sizeof(float));
	}
}

static void Attention_Causal_Mask(Matrix *scores)
{
    for (size_t i = 0; i < scores->rows; i++)
    {
        for (size_t j = i + 1; j < scores->cols; j++)
        {
            Matrix_Set(scores, i, j, -INFINITY);
        }
    }
}

static Tensor Matrix_Tensor_View(const Matrix *matrix) {
	Tensor out = {
		matrix->data,
		{matrix->rows, matrix->cols, 0, 0},
		{matrix->row_stride, 1, 0, 0},
		2,
		matrix->rows * matrix->cols
	};

	return out;
}

int Attention_Init(Attention *layer, size_t embedding_dim, size_t num_heads)
{
	if (num_heads == 0 || embedding_dim == 0 || embedding_dim % num_heads != 0)
	{
		return -1;
	}
	
	*layer = (Attention){0};

	layer->num_heads = num_heads;

	if (Linear_Init(&layer->query, embedding_dim, embedding_dim) != 0 ||
        Linear_Init(&layer->key, embedding_dim, embedding_dim) != 0 ||
        Linear_Init(&layer->value, embedding_dim, embedding_dim) != 0 ||
        Linear_Init(&layer->output, embedding_dim, embedding_dim) != 0)
    {
        Attention_Free(layer);
        return -1;
    }

	return 0;
}

void Attention_Free(Attention *layer)
{
	Linear_Free(&layer->query);
	Linear_Free(&layer->key);
	Linear_Free(&layer->value);
	Linear_Free(&layer->output);
}

void Attention_Forward(const Attention *layer, const Tensor *input, Tensor *output, AttentionCache *cache)
{
	size_t B = input->shape[0];
    size_t T = input->shape[1];
    size_t D = input->shape[2];
    size_t H = layer->num_heads;
    size_t K = D / H;

	float scale = 1.0f / sqrtf((float)K);
	
	Linear_Forward(&layer->query, input, cache->query);
	Linear_Forward(&layer->key, input, cache->key);
	Linear_Forward(&layer->value, input, cache->value);

	for(size_t batch_num = 0; batch_num < B; batch_num++)
	{
		for(size_t head_num = 0; head_num < H; head_num++)
		{
			// extract head
			Matrix *query = Attention_Extract_Head(cache->query, batch_num, head_num, H);
			Matrix *key = Attention_Extract_Head(cache->key, batch_num, head_num, H);
			Matrix *value = Attention_Extract_Head(cache->value, batch_num, head_num, H);

			// Compute S = Q * K^T
			Matrix *key_transposed = Matrix_Transpose(key);
			Matrix *score = Matrix_Multiply(query, key_transposed);
			
			// Scale and mask scores
			for(size_t i = 0; i < score->rows * score->cols; i++)
			{
				score->data[i] *= scale;
			}
			Attention_Causal_Mask(score);	

			// Softmax
			Tensor score_tensor = Matrix_Tensor_View(score);
			SoftMax(&score_tensor, &score_tensor);

			// cache probabilities for backwards pass
			size_t prob_offset = (batch_num * H + head_num) * T * T;
			memcpy(cache->probabilities->data + prob_offset, score->data, T * T * sizeof(float));

			// Multiply by V
			Matrix *context = Matrix_Multiply(score, value);
			
			// Combine heads
			Attention_Insert_Head(cache->context, context, batch_num, head_num, H);

			// free intermediate matrices
			Matrix_Free(query);
			Matrix_Free(key);
			Matrix_Free(value);
			Matrix_Free(key_transposed);
			Matrix_Free(score);
			Matrix_Free(context);
		}
	}
	
	Linear_Forward(&layer->output, cache->context, output);
}


void Attention_Backward(Attention *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const AttentionCache *cache) {
	size_t B = input->shape[0];
    size_t T = input->shape[1];
    size_t D = input->shape[2];
    size_t H = layer->num_heads;
    size_t K = D / H;

	float scale = 1.0f / sqrtf((float)K);
	
	size_t shape[4] = {B, T, D, 0};
	size_t strides[4] = {T * D, D, 1, 0};

	Tensor *grad_context = Tensor_Create(shape, strides);
	Tensor *grad_query = Tensor_Create(shape, strides);
	Tensor *grad_key = Tensor_Create(shape, strides);
	Tensor *grad_value = Tensor_Create(shape, strides);

	Tensor *grad_input_query = Tensor_Create(shape, strides);
	Tensor *grad_input_key = Tensor_Create(shape, strides);
	Tensor *grad_input_value = Tensor_Create(shape, strides);

	Linear_Backward(&layer->output, cache->context, grad_output, grad_context);
	
	for(size_t batch_num = 0; batch_num < B; batch_num++)
	{
		for(size_t head_num = 0; head_num < H; head_num++)
		{
			// extract head
			Matrix *query = Attention_Extract_Head(cache->query, batch_num, head_num, H);
			Matrix *key = Attention_Extract_Head(cache->key, batch_num, head_num, H);
			Matrix *value = Attention_Extract_Head(cache->value, batch_num, head_num, H);
			
			// compute gradient wrt context, probability, value, and score
			Matrix *dC = Attention_Extract_Head(grad_context, batch_num, head_num, H);

			Matrix *value_transposed = Matrix_Transpose(value);
			Matrix *dP = Matrix_Multiply(dC, value_transposed);

			size_t prob_offset = (batch_num * H + head_num) * T * T;
			Matrix prob = {
				cache->probabilities->data + prob_offset,
				T,
				T,
				T
			};
			Matrix *prob_transposed = Matrix_Transpose(&prob);
			Matrix *dV = Matrix_Multiply(prob_transposed, dC);

			Tensor prob_tensor = Matrix_Tensor_View(&prob);
			Tensor dP_tensor = Matrix_Tensor_View(dP);
			Matrix *dS = Matrix_Create(T, T);
			Tensor dS_tensor = Matrix_Tensor_View(dS);
			SoftMax_Backward(&prob_tensor, &dP_tensor, &dS_tensor);

			// scale
			for (size_t i = 0; i < dS->rows * dS->cols; i++)
			{
				dS->data[i] *= scale;
			}

			// gradients wrt to query and key
			Matrix *dQ = Matrix_Multiply(dS, key);
			
			Matrix *dS_transposed = Matrix_Transpose(dS);
			Matrix *dK = Matrix_Multiply(dS_transposed, query);

			// combine gradient heads
			Attention_Insert_Head(grad_query, dQ, batch_num, head_num, H);
			Attention_Insert_Head(grad_key, dK, batch_num, head_num, H);
			Attention_Insert_Head(grad_value, dV, batch_num, head_num, H);

			// free intermediate matrices
            Matrix_Free(query);
            Matrix_Free(key);
            Matrix_Free(value);

            Matrix_Free(dC);
            Matrix_Free(dP);
            Matrix_Free(dV);
            Matrix_Free(dS);
            Matrix_Free(dQ);
            Matrix_Free(dK);

            Matrix_Free(value_transposed);
            Matrix_Free(prob_transposed);
            Matrix_Free(dS_transposed);
		}
	}
	Linear_Backward(&layer->query, input, grad_query, grad_input_query);
	Linear_Backward(&layer->key, input, grad_key, grad_input_key);
	Linear_Backward(&layer->value, input, grad_value, grad_input_value);

	for (size_t i = 0; i < input->size; i++)
	{
		grad_input->data[i] = grad_input_query->data[i] + grad_input_key->data[i] + grad_input_value->data[i];
	}

	// free gradient tensors
    Tensor_Free(grad_context);
    Tensor_Free(grad_query);
    Tensor_Free(grad_key);
    Tensor_Free(grad_value);
    Tensor_Free(grad_input_query);
    Tensor_Free(grad_input_key);
    Tensor_Free(grad_input_value);
}

void AttentionCache_Init(AttentionCache *cache, size_t batch_size, size_t seq_len, size_t embedding_dim, size_t num_heads)
{
	size_t shape[4] = {batch_size, seq_len, embedding_dim, 0};
    size_t strides[4] = {seq_len * embedding_dim, embedding_dim, 1, 0};

    cache->query = Tensor_Create(shape, strides);
    cache->key = Tensor_Create(shape, strides);
    cache->value = Tensor_Create(shape, strides);
    cache->context = Tensor_Create(shape, strides);

	size_t prob_shape[4] = {batch_size, num_heads, seq_len, seq_len};
    size_t prob_strides[4] = {num_heads * seq_len * seq_len, seq_len * seq_len, seq_len, 1};

    cache->probabilities = Tensor_Create(prob_shape, prob_strides);
}

void AttentionCache_Free(AttentionCache *cache)
{
    Tensor_Free(cache->query);
    Tensor_Free(cache->key);
    Tensor_Free(cache->value);
    Tensor_Free(cache->probabilities);
    Tensor_Free(cache->context);
}

int TransformerBlock_Init(TransformerBlock *block, size_t embedding_dim, size_t num_heads, size_t feedforward_dim)
{
    LayerNorm_Init(&block->attention_norm, embedding_dim, 1e-5f);
    Attention_Init(&block->attention, embedding_dim, num_heads);
    LayerNorm_Init(&block->feedforward_norm, embedding_dim, 1e-5f);
    FeedForward_Init(&block->feedforward, embedding_dim, feedforward_dim);
    return 0;
}

void TransformerBlock_Forward(const TransformerBlock *block, const Tensor *input, Tensor *output, TransformerBlockCache *cache)
{
    LayerNorm_Forward(&block->attention_norm, input, cache->attention_normalized);
    Attention_Forward(&block->attention, cache->attention_normalized, cache->attention_output, &cache->attention);
    Residual_Add(input, cache->attention_output, cache->attention_residual);

    LayerNorm_Forward(&block->feedforward_norm, cache->attention_residual, cache->feedforward_normalized);
    FeedForward_Forward(&block->feedforward, cache->feedforward_normalized, cache->feedforward_hidden, cache->feedforward_activated, cache->feedforward_output);
    Residual_Add(cache->attention_residual, cache->feedforward_output, output);
}

void TransformerBlock_Backward(TransformerBlock *block, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const TransformerBlockCache *cache)
{
    size_t shape[4] = {
        input->shape[0], input->shape[1], input->shape[2], input->shape[3]
    };
    size_t strides[4] = {
        input->strides[0], input->strides[1],
        input->strides[2], input->strides[3]
    };

    Tensor *grad_attention_residual = Tensor_Create(shape, strides);
    Tensor *grad_feedforward_output = Tensor_Create(shape, strides);
    Tensor *grad_feedforward_normalized = Tensor_Create(shape, strides);
    Tensor *grad_feedforward_residual = Tensor_Create(shape, strides);
    Tensor *grad_attention_normalized = Tensor_Create(shape, strides);
    Tensor *grad_attention_input = Tensor_Create(shape, strides);

    Residual_Backward(grad_output, grad_attention_residual, grad_feedforward_output);
    FeedForward_Backward(&block->feedforward, cache->feedforward_normalized, cache->feedforward_hidden, grad_feedforward_output, grad_feedforward_normalized);
    LayerNorm_Backward(&block->feedforward_norm, cache->attention_residual, grad_feedforward_normalized, grad_feedforward_residual);

    for (size_t index = 0; index < input->size; index++)
    {
        grad_attention_residual->data[index] += grad_feedforward_residual->data[index];
    }

    Attention_Backward(&block->attention, cache->attention_normalized, grad_attention_residual, grad_attention_normalized, &cache->attention);
    LayerNorm_Backward(&block->attention_norm, input, grad_attention_normalized, grad_attention_input);

    for (size_t index = 0; index < input->size; index++)
    {
        grad_input->data[index] = grad_attention_residual->data[index] + grad_attention_input->data[index];
    }

    Tensor_Free(grad_attention_residual);
    Tensor_Free(grad_feedforward_output);
    Tensor_Free(grad_feedforward_normalized);
    Tensor_Free(grad_feedforward_residual);
    Tensor_Free(grad_attention_normalized);
    Tensor_Free(grad_attention_input);
}

void TransformerBlock_Free(TransformerBlock *block)
{
    LayerNorm_Free(&block->attention_norm);
    Attention_Free(&block->attention);
    LayerNorm_Free(&block->feedforward_norm);
    FeedForward_Free(&block->feedforward);
}

void TransformerBlockCache_Init(TransformerBlockCache *cache, size_t batch_size, size_t sequence_length, size_t embedding_dim, size_t num_heads, size_t feedforward_dim)
{
    size_t shape[4] = {batch_size, sequence_length, embedding_dim, 0};
    size_t strides[4] = {
        sequence_length * embedding_dim, embedding_dim, 1, 0
    };
    size_t hidden_shape[4] = {
        batch_size, sequence_length, feedforward_dim, 0
    };
    size_t hidden_strides[4] = {
        sequence_length * feedforward_dim, feedforward_dim, 1, 0
    };

    cache->attention_normalized = Tensor_Create(shape, strides);
    cache->attention_output = Tensor_Create(shape, strides);
    cache->attention_residual = Tensor_Create(shape, strides);
    cache->feedforward_normalized = Tensor_Create(shape, strides);
    cache->feedforward_hidden = Tensor_Create(hidden_shape, hidden_strides);
    cache->feedforward_activated = Tensor_Create(hidden_shape, hidden_strides);
    cache->feedforward_output = Tensor_Create(shape, strides);
    cache->output = Tensor_Create(shape, strides);

    AttentionCache_Init(&cache->attention, batch_size, sequence_length, embedding_dim, num_heads);
}

void TransformerBlockCache_Free(TransformerBlockCache *cache)
{
    Tensor_Free(cache->attention_normalized);
    Tensor_Free(cache->attention_output);
    Tensor_Free(cache->attention_residual);
    Tensor_Free(cache->feedforward_normalized);
    Tensor_Free(cache->feedforward_hidden);
    Tensor_Free(cache->feedforward_activated);
    Tensor_Free(cache->feedforward_output);
    Tensor_Free(cache->output);
    AttentionCache_Free(&cache->attention);
}
