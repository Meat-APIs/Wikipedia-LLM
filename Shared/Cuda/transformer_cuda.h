#ifndef TRANSFORMER_CUDA_H
#define TRANSFORMER_CUDA_H

#include <cuda_runtime_api.h>

#include "transformer.h"

#ifdef __cplusplus
extern "C" {
#endif

	cudaError_t Attention_Init_CUDA(Attention *layer, size_t embedding_dim, size_t num_heads);

	cudaError_t Attention_Forward_CUDA(const Attention *layer, const Tensor *input, Tensor *output, AttentionCache *cache);

	cudaError_t Attention_Backward_CUDA(Attention *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const AttentionCache *cache);

	cudaError_t Attention_Free_CUDA(Attention *layer);

	cudaError_t AttentionCache_Init_CUDA(AttentionCache *cache, size_t batch_size, size_t seq_len, size_t embedding_dim, size_t num_heads);

	cudaError_t AttentionCache_Free_CUDA(AttentionCache *cache);

	cudaError_t TransformerBlock_Init_CUDA(TransformerBlock *block, size_t embedding_dim, size_t num_heads, size_t feedforward_dim);
	
	cudaError_t TransformerBlock_Forward_CUDA(const TransformerBlock *block, const Tensor *input, Tensor *output, TransformerBlockCache *cache);
	
	cudaError_t TransformerBlock_Backward_CUDA(TransformerBlock *block, const Tensor *input, const Tensor *grad_output, Tensor *grad_input, const TransformerBlockCache *cache);
	
	cudaError_t TransformerBlock_Free_CUDA(TransformerBlock *block);

	cudaError_t TransformerBlockCache_Init_CUDA(TransformerBlockCache *cache, size_t batch_size, size_t sequence_length, size_t embedding_dim, size_t num_heads, size_t feedforward_dim);
	
	cudaError_t TransformerBlockCache_Free_CUDA(TransformerBlockCache *cache);

#ifdef __cplusplus
}
#endif
#endif
