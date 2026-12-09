#pragma once

#include <stddef.h>

#include "model.h"

typedef struct
{
    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;
    float weight_decay;
    size_t timestep;
} AdamW;

#ifdef __cplusplus
extern "C" {
#endif

void AdamW_Init(AdamW *optimizer, float learning_rate, float weight_decay);
void AdamW_Step(AdamW *optimizer, Model *model, float gradient_scale);

#ifdef __cplusplus
}
#endif
