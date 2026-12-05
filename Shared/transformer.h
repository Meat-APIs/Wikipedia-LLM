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
