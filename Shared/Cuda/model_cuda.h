#ifndef MODEL_CUDA_H
#define MODEL_CUDA_H

#include <cuda_runtime_api.h>

#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

	cudaError_t Model_Create_CUDA(Model **model, const ModelConfiguration *config);
	cudaError_t Model_Free_CUDA(Model *model);

	cudaError_t Model_Forward_CUDA(Model *model, const Token *token_ids);
	cudaError_t Model_Backward_CUDA(Model *model, const Token *token_ids, const Tensor *grad_logits);
	cudaError_t Model_Zero_Gradients_CUDA(Model *model);

	int Model_Save_CUDA(const Model *model, const char *filename);
	int Model_Load_CUDA(Model *model, const char *filename);

	cudaError_t Model_Generate_CUDA(Model *model, const Token *prompt, size_t prompt_length, Token *generated, size_t max_tokens, size_t *generated_count);

#ifdef __cplusplus
}
#endif

#endif
