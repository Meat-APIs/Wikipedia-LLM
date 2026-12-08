#include "training.h"

#include <stdio.h>
#include <stdlib.h>

float Training_Step(Model *model, DatasetBatch *batch, AdamW *optimizer, Tensor *grad_logits)
{
    size_t target_count = batch->batch_size * batch->context_length;
    Tensor *logits = Model_Forward(model, batch->inputs);
    float loss = Cross_Entropy_Forward(logits, batch->targets, target_count);

    Cross_Entropy_Backward(logits, batch->targets, target_count, grad_logits);
    Model_Zero_Gradients(model);
    Model_Backward(model, batch->inputs, grad_logits);
    AdamW_Step(optimizer, model);

    return loss;
}

void Training_Run(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps)
{
    size_t grad_shape[4] = {
        model->config.batch_size,
        model->config.context_length,
        model->config.vocab_size,
        0
    };

    size_t grad_strides[4] = {
        model->config.context_length * model->config.vocab_size,
        model->config.vocab_size,
        1,
        0
    };

    DatasetBatch *batch = DatasetBatch_Create(model->config.batch_size, model->config.context_length);
    Tensor *grad_logits = Tensor_Create(grad_shape, grad_strides);

    for (size_t step = 0; step < steps; step++)
    {
        float loss;

        Dataset_Get_Batch(dataset, batch);
        loss = Training_Step(model, batch, optimizer, grad_logits);
        printf("step %zu | loss %.6f\n", step + 1, loss);
    }

    Tensor_Free(grad_logits);
    DatasetBatch_Free(batch);
}
