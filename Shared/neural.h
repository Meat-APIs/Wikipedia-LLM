#pragma once

#include <stddef.h>
#include <stdint.h>

#include "tensor.h"
#include "tokenizer.h"
#include "parameter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Neural Network Math and Activation Functions
void Seed_Random(unsigned seed);
float Random_Float(float min, float max);

void SoftMax(const Tensor *input, Tensor *output);
void SoftMax_Backward(const Tensor *output, const Tensor *grad_output, Tensor *grad_input);

void GELU(const Tensor *input, Tensor *output);
void GELU_Backward(const Tensor *input, const Tensor *grad_output, Tensor *grad_input);

void LayerNorm_Normalize(const Tensor *input, Tensor *output, float epsilon);

float Cross_Entropy_Forward(const Tensor *logits, const Token *targets, size_t num_targets);
void Cross_Entropy_Backward(const Tensor *logits, const Token *targets, size_t num_targets, Tensor *grad_logits);

// Linear Layer
typedef struct
{
	Parameter weights;
	Parameter bias;
} Linear;

int Linear_Init(Linear *layer, size_t in_features, size_t out_features);
void Linear_Forward(const Linear *layer, const Tensor *input, Tensor *output);
void Linear_Backward(Linear *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input);
void Linear_Free(Linear *layer);

// Embedding Layer
typedef struct
{
    Parameter embeddings;
} Embedding;

int Embedding_Init(Embedding *layer, size_t vocab_size, size_t embedding_dim);
void Embedding_Forward(const Embedding *layer, const Token *token_ids, size_t num_tokens, Tensor *output);
void Embedding_Backward(Embedding *layer, const Token *token_ids, size_t num_tokens, const Tensor *grad_output);
void Embedding_Free(Embedding *layer);

// Layer Normalization
typedef struct
{
    Parameter gamma;
    Parameter beta;
    float epsilon;
} LayerNorm;

int LayerNorm_Init(LayerNorm *layer, size_t normalized_dim, float epsilon);
void LayerNorm_Forward(const LayerNorm *layer, const Tensor *input, Tensor *output);
void LayerNorm_Backward(LayerNorm *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input);
void LayerNorm_Free(LayerNorm *layer);

// Residual Connections
void Residual_Add(
    const Tensor *input,
    const Tensor *layer_output,
    Tensor *output
);

void Residual_Backward(
    const Tensor *grad_output,
    Tensor *grad_input,
    Tensor *grad_layer_output
);

typedef struct
{
    Linear first_layer;
    Linear second_layer;
} FeedForward;

int FeedForward_Init(FeedForward *layer, size_t embedding_dim, size_t feedforward_dim);
void FeedForward_Forward(const FeedForward *layer, const Tensor *input, Tensor *hidden, Tensor *activated, Tensor *output);
void FeedForward_Backward(FeedForward *layer, const Tensor *input, const Tensor *hidden, const Tensor *grad_output, Tensor *grad_input);
void FeedForward_Free(FeedForward *layer);

#ifdef __cplusplus
}
#endif
