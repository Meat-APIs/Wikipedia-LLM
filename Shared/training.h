#pragma once

#include "dataset.h"
#include "model.h"
#include "optimizer.h"

float Training_Step(Model *model, DatasetBatch *batch, AdamW *optimizer, Tensor *grad_logits, int update_optimizer);
void Training_Run(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps, int print_steps);
