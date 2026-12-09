#pragma once

#include "neural.h"
#include "tensor.h"

typedef struct
{
	Linear query;
	Linear key;
	Linear value;
	Linear output;
	size_t num_heads;
} Attention;

typedef struct
{
	Tensor *query;
	Tensor *key;
	Tensor *value;
	Tensor *probabilities;
	Tensor *context;
} AttentionCache;

int Attention_Init(Attention *layer, size_t embedding_dim, size_t num_heads);

void Attention_Forward(const Attention *layer, const Tensor *input, Tensor *output, AttentionCache *cache);

void Attention_Backward(Attention *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const AttentionCache *cache);

void Attention_Free(Attention *layer);

void AttentionCache_Init(AttentionCache *cache, size_t batch_size, size_t seq_len, size_t embedding_dim, size_t num_heads);

void AttentionCache_Free(AttentionCache *cache);

typedef struct
{
    LayerNorm attention_norm;
    Attention attention;
    LayerNorm feedforward_norm;
    FeedForward feedforward;
} TransformerBlock;

typedef struct
{
    Tensor *attention_normalized;
    Tensor *attention_output;
    Tensor *attention_residual;
    Tensor *feedforward_normalized;
    Tensor *feedforward_hidden;
    Tensor *feedforward_activated;
    Tensor *feedforward_output;
    Tensor *output;
    AttentionCache attention;
} TransformerBlockCache;

int TransformerBlock_Init(TransformerBlock *block, size_t embedding_dim, size_t num_heads, size_t feedforward_dim);
void TransformerBlock_Forward(const TransformerBlock *block, const Tensor *input, Tensor *output, TransformerBlockCache *cache);
void TransformerBlock_Backward(TransformerBlock *block, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const TransformerBlockCache *cache);
void TransformerBlock_Free(TransformerBlock *block);

void TransformerBlockCache_Init(TransformerBlockCache *cache, size_t batch_size, size_t sequence_length, size_t embedding_dim, size_t num_heads, size_t feedforward_dim);
void TransformerBlockCache_Free(TransformerBlockCache *cache);
