#include "training.h"
#include "model_config.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

float Training_Step(Model *model, DatasetBatch *batch, AdamW *optimizer, Tensor *grad_logits, int update_optimizer)
{
    size_t target_count = batch->batch_size * batch->context_length;
    Tensor *logits = Model_Forward(model, batch->inputs);
    float loss = Cross_Entropy_Forward(logits, batch->targets, target_count);

    Cross_Entropy_Backward(logits, batch->targets, target_count, grad_logits);
    Model_Backward(model, batch->inputs, grad_logits);
    if (update_optimizer)
    {
        AdamW_Step(optimizer, model, 1.0f / (float)GRADIENT_ACCUMULATION_STEPS);
        Model_Zero_Gradients(model);
    }

    return loss;
}

void Training_Run(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps, int print_steps)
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
    struct timeval start;
    struct timeval end;

    Model_Zero_Gradients(model);
    gettimeofday(&start, NULL);
    for (size_t step = 0; step < steps; step++)
    {
        float loss;

        Dataset_Get_Batch(dataset, batch);
        loss = Training_Step(model, batch, optimizer, grad_logits, (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0 || step + 1 == steps);
        if (print_steps)
            printf("step %zu | loss %.6f\n", step + 1, loss);
    }
    gettimeofday(&end, NULL);

    double elapsed = (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_usec - start.tv_usec) / 1000000.0;
    double tokens = (double)steps * (double)model->config.batch_size * (double)model->config.context_length;
    printf("\ntraining time: %.6f s\n", elapsed);
    if (elapsed > 0.0)
        printf("throughput: %.2f tokens/s\n", tokens / elapsed);

    Tensor_Free(grad_logits);
    DatasetBatch_Free(batch);
}
