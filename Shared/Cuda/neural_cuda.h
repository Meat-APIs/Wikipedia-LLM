#ifndef NEURAL_CUDA_H
#define NEURAL_CUDA_H

#include <cuda_runtime_api.h>

#include "neural.h"

#ifdef __cplusplus
extern "C" {
#endif

	// Neural network math & activation functions
	cudaError_t SoftMax_CUDA(const Tensor *input, Tensor *output);
	cudaError_t SoftMax_Backward_CUDA(const Tensor *output, const Tensor *grad_output, Tensor *grad_input);

	cudaError_t GELU_CUDA(const Tensor *input, Tensor *output);
	cudaError_t GELU_Backward_CUDA(const Tensor *input, const Tensor *grad_output, Tensor *grad_input);

	cudaError_t LayerNorm_Normalize_CUDA(const Tensor *input, Tensor *output, float epsilon);

	cudaError_t Cross_Entropy_Forward_CUDA(const Tensor *logits, const Token *targets, size_t num_targets, float *loss);
	cudaError_t Cross_Entropy_Backward_CUDA(const Tensor *logits, const Token *targets, size_t num_targets, Tensor *grad_logits);

	// Linear Layer
	cudaError_t Linear_Init_CUDA(Linear *layer, size_t in_features, size_t out_features);
	cudaError_t Linear_Forward_CUDA(const Linear *layer, const Tensor *input, Tensor *output);
	cudaError_t Linear_Backward_CUDA(Linear *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input);
	cudaError_t Linear_Free_CUDA(Linear *layer);

	// Embedding Layer
	cudaError_t Embedding_Init_CUDA(Embedding *layer, size_t vocab_size, size_t embedding_dim);
	cudaError_t Embedding_Forward_CUDA(const Embedding *layer, const Token *token_ids, size_t num_tokens, Tensor *output);
	cudaError_t Embedding_Backward_CUDA(Embedding *layer, const Token *token_ids, size_t num_tokens, const Tensor *grad_output);
	cudaError_t Embedding_Free_CUDA(Embedding *layer);

	// Layer Normalization
	cudaError_t LayerNorm_Init_CUDA(LayerNorm *layer, size_t normalized_dim, float epsilon);
	cudaError_t LayerNorm_Forward_CUDA(const LayerNorm *layer, const Tensor *input, Tensor *output);
	cudaError_t LayerNorm_Backward_CUDA(LayerNorm *layer, const Tensor *input, const Tensor *grad_output, Tensor *grad_input);
	cudaError_t LayerNorm_Free_CUDA(LayerNorm *layer);

	// Residual Connections
	cudaError_t Residual_Add_CUDA(
		const Tensor *input,
		const Tensor *layer_output,
		Tensor *output
	);

	cudaError_t Residual_Backward_CUDA(
		const Tensor *grad_output,
		Tensor *grad_input,
		Tensor *grad_layer_output
	);

	cudaError_t FeedForward_Init_CUDA(FeedForward *layer, size_t embedding_dim, size_t feedforward_dim);
	cudaError_t FeedForward_Forward_CUDA(const FeedForward *layer, const Tensor *input, Tensor *hidden, Tensor *activated, Tensor *output);
	cudaError_t FeedForward_Backward_CUDA(FeedForward *layer, const Tensor *input, const Tensor *hidden, const Tensor *activated, const Tensor *grad_output, Tensor *grad_activated, Tensor *grad_hidden, Tensor *grad_input);
	cudaError_t FeedForward_Free_CUDA(FeedForward *layer);

#ifdef __cplusplus
}
#endif
#endif
