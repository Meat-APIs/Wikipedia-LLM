#ifndef OPTIMIZER_CUDA_H
#define OPTIMIZER_CUDA_H

#include <cuda_runtime_api.h>

#include "optimizer.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

void AdamW_Step_CUDA(AdamW *optimizer, Model *model, float gradient_scale);

#ifdef __cplusplus
}
#endif
#endif
