#ifndef TRAINING_CUDA_H
#define TRAINING_CUDA_H

#include <cuda_runtime_api.h>

#include "dataset.h"
#include "model.h"
#include "optimizer.h"

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t Training_Step_CUDA(Model *model, DatasetBatch *batch, AdamW *optimizer, Tensor *grad_logits, Token *d_inputs, Token *d_targets, float *d_loss, float *loss, int update_optimizer);

cudaError_t Training_Run_CUDA(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps, int print_steps);

#ifdef __cplusplus
}
#endif
#endif
