#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "neural.h"

// constants for gelu calculations
static const float GELU_A = 0.7978845608f; // sqrt(2/pi)
static const float GELU_B = 0.044715f;

void Seed_Random(unsigned seed)
{
	srand(seed);
}

float Random_Float(float min, float max)
{
	return min + ((float)rand() / (float)RAND_MAX) * (max - min);
}

void SoftMax(const Tensor *input, Tensor *output) 
{
	size_t n = input->shape[input->rank - 1];
	size_t num_vectors = input->size / n;

	for(size_t i = 0; i < num_vectors; i++)
	{
		size_t offset = i * n;
		float max = input->data[offset];

		for(size_t j = 1; j < n; j++) 
		{
			if(input->data[offset + j] > max)
			{
				max = input->data[offset + j];
			}
		}

		float sum = 0.0f;

		for (size_t j = 0; j < n; j++)
		{
			output->data[offset + j] = expf(input->data[offset + j] - max);

			sum += output->data[offset + j];
		}

		for (size_t j = 0; j < n; j++)
		{
			output->data[offset + j] /= sum;
		}
	}
}

void SoftMax_Backward(const Tensor *output, const Tensor *grad_output, Tensor *grad_input) {
	size_t n = output->shape[output->rank - 1];
	size_t num_vectors = output->size / n;

	for(size_t i = 0; i < num_vectors; i++)
	{
		size_t offset = i * n;
		float dot_prod = 0.0f;

		for(size_t j = 0; j < n; j++) 
		{
			dot_prod += grad_output->data[offset + j] * output->data[offset + j];
		}

		for (size_t j = 0; j < n; j++)
        {
            grad_input->data[offset + j] = output->data[offset + j] * (grad_output->data[offset + j] - dot_prod);
        }
	}
}

// tanh approximation of erf is used for gelu
static float GELU_Tanh(float x) 
{
	return tanhf(GELU_A * (x + GELU_B * x * x * x));
}

void GELU(const Tensor *input, Tensor *output) {
	for (size_t i = 0; i < input->size; i++) 
	{
		float x = input->data[i];
		output->data[i] = x / 2 * (1 + GELU_Tanh(x));
	}
}

void GELU_Backward(const Tensor *input, const Tensor *grad_output, Tensor *grad_input) 
{
	for (size_t i = 0; i < input->size; i++)
	{
		float x = input->data[i];
		float t = GELU_Tanh(x);

		grad_input->data[i] = grad_output->data[i] * ((1 + t)/2 + x/2 * (1 - t*t) * GELU_A * (1 + 3 * GELU_B * x * x));
	}
}

void LayerNorm_Normalize(const Tensor *input, Tensor *output, float epsilon)
{
	size_t n = input->shape[input->rank - 1];
	size_t num_vectors = input->size / n;

	for (size_t i = 0; i < num_vectors; i++)
	{
		size_t offset = i * n;

		float mean = 0.0f;

		for(size_t j = 0; j < n; j++)
		{
			mean += input->data[offset + j];
		}
		mean /= n;

		float variance = 0.0f;
		float difference;

		for(size_t j = 0; j < n; j++)
		{
			difference = input->data[offset + j] - mean;
			variance += difference * difference;
		}
		variance /= n;

		float denominator = 1.0f / sqrtf(variance + epsilon);

		for(size_t j = 0; j < n; j++)
		{
			output->data[offset + j] = (input->data[offset + j] - mean) * denominator;
		}
	}
}

float Cross_Entropy_Forward(const Tensor *logits, const Token *targets, size_t num_targets)
{	
	size_t n = logits->shape[logits->rank - 1];
	float total_loss = 0.0f;
	
	for(size_t i = 0; i < num_targets; i++)
	{
		size_t offset = i * n;
		float max = logits->data[offset];

		for(size_t j = 1; j < n; j++)
		{
			if(logits->data[offset + j] > max)
			{
				max = logits->data[offset + j];
			}
		}

		float loss = 0.0f;
		
		for (size_t j = 0; j < n; j++)
		{
			loss += expf(logits->data[offset + j] - max);
		}

		loss = logf(loss) + (max - logits->data[offset + targets[i]]);

		total_loss += loss;
	}

	return total_loss / num_targets; 
}

void Cross_Entropy_Backward(const Tensor *logits, const Token *targets, size_t num_targets, Tensor *grad_logits)
{
	size_t n = logits->shape[logits->rank - 1];
	
	SoftMax(logits, grad_logits);

	for(size_t i = 0; i < num_targets; i++)
	{
		size_t offset = i * n;

		grad_logits->data[offset + targets[i]] -= 1.0f;

		for(size_t j = 0; j < n; j++) 
		{
			grad_logits->data[offset + j] /= num_targets;
		}
	}
}

// Linear Layer
int Linear_Init(Linear *layer, size_t in_features, size_t out_features)
{
	if(Parameter_Init(&layer->weights, in_features, out_features) + Parameter_Init(&layer->bias, 1, out_features) != 0)
	{
		Linear_Free(layer);
		return -1;
	}

	float limit = sqrtf(6.0f / (in_features + out_features));
	Parameter_Randomize(&layer->weights, -limit, limit);
	return 0;
}

void Linear_Forward(const Linear *layer, const Tensor *input, Tensor *output)
{
	size_t in_features = layer->weights.rows;
    size_t out_features = layer->weights.cols;
    size_t n = input->size / in_features;

    for (size_t i = 0; i < n; i++)
    {
        for (size_t j = 0; j < out_features; j++)
        {
            float sum = layer->bias.value[j];

            for (size_t k = 0; k < in_features; k++)
            {
                sum += input->data[i * in_features + k]
                     * layer->weights.value[k * out_features + j];
            }

            output->data[i * out_features + j] = sum;
        }
    }
}

void Linear_Backward(Linear *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input)
{
	size_t in_features = layer->weights.rows;
    size_t out_features = layer->weights.cols;
    size_t n = input->size / in_features;

    Tensor_Zero(grad_input);

    for (size_t i = 0; i < n; i++)
    {
        for (size_t j = 0; j < out_features; j++)
        {
            float grad = grad_output->data[i * out_features + j];

            layer->bias.gradient[j] += grad;

            for (size_t k = 0; k < in_features; k++)
            {
                layer->weights.gradient[k * out_features + j] += input->data[i * in_features + k] * grad;

                grad_input->data[i * in_features + k] += layer->weights.value[k * out_features + j] * grad;
            }
        }
    }
}

void Linear_Free(Linear *layer)
{
	Parameter_Free(&layer->weights);
	Parameter_Free(&layer->bias);
}

// Embedding Layer
int Embedding_Init(Embedding *layer, size_t vocab_size, size_t embedding_dim)
{
	if(Parameter_Init(&layer->embeddings, vocab_size, embedding_dim) != 0) 
	{
		Parameter_Free(&layer->embeddings);
		return -1;
	};
	Parameter_Randomize(&layer->embeddings, -0.2, 0.2);
	return 0;
}

void Embedding_Forward(const Embedding *layer, const Token *token_ids, size_t num_tokens, Tensor *output)
{
	size_t dim = layer->embeddings.cols;
	for(size_t i = 0; i < num_tokens; i++)
	{
		memcpy(output->data + i * dim, layer->embeddings.value + token_ids[i] * dim, dim * sizeof(float));
	}
}

void Embedding_Backward(Embedding *layer, const Token *token_ids, size_t num_tokens, const Tensor *grad_output)
{
	size_t dim = layer->embeddings.cols;
	for(size_t i = 0; i < num_tokens; i++) 
	{
		Token token = token_ids[i];

		for(size_t j = 0; j < dim; j++) 
		{
			layer->embeddings.gradient[token * dim + j] += grad_output->data[i * dim + j];
		}
	}
}

void Embedding_Free(Embedding *layer)
{
	Parameter_Free(&layer->embeddings);
}

// Layer Normalization
int LayerNorm_Init(LayerNorm *layer, size_t normalized_dim, float epsilon) {
	if(Parameter_Init(&layer->gamma, 1, normalized_dim) + Parameter_Init(&layer->beta, 1, normalized_dim) != 0)
	{
		LayerNorm_Free(layer);
		return -1;
	}

	for (size_t i = 0; i < normalized_dim; i++)
	{
		layer->gamma.value[i] = 1;
	}

	layer->epsilon = epsilon;
	return 0;
}

void LayerNorm_Forward(const LayerNorm *layer, const Tensor *input, Tensor *output) {
	
	LayerNorm_Normalize(input, output, layer->epsilon);

	size_t dim = layer->gamma.cols;
	size_t num_vectors = input->size / dim;

	for(size_t i = 0; i < num_vectors; i++) 
	{
		size_t offset = i * dim;

		for(size_t j = 0; j < dim; j++) 
		{
			output->data[offset + j] = output->data[offset + j] * layer->gamma.value[j] + layer->beta.value[j];
		}
	}
}

void LayerNorm_Backward(LayerNorm *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input)
{
	size_t dim = input->shape[input->rank - 1];
	size_t num_vectors = input->size / dim;

	for(size_t i = 0; i < num_vectors; i++)
	{
		size_t offset = i * dim;

		float mean = 0.0f;

		for(size_t j = 0; j < dim; j++)
		{
			mean += input->data[offset + j];
		}
		mean /= dim;

		float variance = 0.0f;
		float difference;

		for(size_t j = 0; j < dim; j++)
		{
			difference = input->data[offset + j] - mean;
			variance += difference * difference;
		}
		variance /= dim;

		float inv_stdev = 1.0f / sqrtf(variance + layer->epsilon);
		float sum_q = 0.0f;
		float sum_q_x_hat = 0.0f;
        
		for (size_t j = 0; j < dim; j++)
        {
            float x_hat = (input->data[offset + j] - mean) * inv_stdev;

            float g = grad_output->data[offset + j];
            float q = g * layer->gamma.value[j];

            layer->gamma.gradient[j] += g * x_hat;
            layer->beta.gradient[j] += g;

            sum_q += q;
            sum_q_x_hat += q * x_hat;
        }

        for (size_t j = 0; j < dim; j++)
        {
            float x_hat = (input->data[offset + j] - mean) * inv_stdev;

            float q = grad_output->data[offset + j] * layer->gamma.value[j];

            grad_input->data[offset + j] = inv_stdev * (q - sum_q / dim - x_hat * sum_q_x_hat / dim);
        }
	}	
}

void LayerNorm_Free(LayerNorm *layer) {
	Parameter_Free(&layer->gamma);
	Parameter_Free(&layer->beta);
}

// Residual Connections
void Residual_Add(const Tensor *input, const Tensor *layer_output, Tensor *output)
{
	for (size_t i = 0; i < input->size; i++)
    {
        output->data[i] = input->data[i] + layer_output->data[i];
    }
}

void Residual_Backward(const Tensor *grad_output, Tensor *grad_input, Tensor *grad_layer_output) {
	size_t bytes = grad_output->size * sizeof(float);

    memcpy(grad_input->data, grad_output->data, bytes);
    memcpy(grad_layer_output->data, grad_output->data, bytes);
}

int FeedForward_Init(FeedForward *layer, size_t embedding_dim, size_t feedforward_dim)
{
	Linear_Init(&layer->first_layer, embedding_dim, feedforward_dim);
	Linear_Init(&layer->second_layer, feedforward_dim, embedding_dim);
	return 0;
}

void FeedForward_Forward(const FeedForward *layer, const Tensor *input, Tensor *hidden, Tensor *activated, Tensor *output)
{
	Linear_Forward(&layer->first_layer, input, hidden);
	GELU(hidden, activated);
	Linear_Forward(&layer->second_layer, activated, output);
}

void FeedForward_Backward(FeedForward *layer, const Tensor *input, const Tensor *hidden, const Tensor *grad_output, Tensor *grad_input)
{
	size_t activated_shape[4] = {
		hidden->shape[0], hidden->shape[1], hidden->shape[2], hidden->shape[3]
	};
	size_t activated_strides[4] = {
		hidden->strides[0], hidden->strides[1], hidden->strides[2], hidden->strides[3]
	};

	Tensor *activated = Tensor_Create(activated_shape, activated_strides);
	Tensor *grad_activated = Tensor_Create(activated_shape, activated_strides);
	Tensor *grad_hidden = Tensor_Create(activated_shape, activated_strides);

	GELU(hidden, activated);
	Linear_Backward(&layer->second_layer, activated, grad_output, grad_activated);
	GELU_Backward(hidden, grad_activated, grad_hidden);
	Linear_Backward(&layer->first_layer, input, grad_hidden, grad_input);

	Tensor_Free(activated);
	Tensor_Free(grad_activated);
	Tensor_Free(grad_hidden);
}

void FeedForward_Free(FeedForward *layer)
{
	Linear_Free(&layer->first_layer);
	Linear_Free(&layer->second_layer);
}
