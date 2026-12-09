#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#include "training_cuda.h"
#include "model_config.h"
#include "model_cuda.h"
#include "optimizer_cuda.h"
#include "tensor_cuda.h"
#include "neural_cuda.h"

cudaError_t Training_Step_CUDA(Model *model, DatasetBatch *batch, AdamW *optimizer, Tensor *grad_logits, Token *d_inputs, Token *d_targets, float *d_loss, float *loss, int update_optimizer)
{
	size_t target_count = batch->batch_size * batch->context_length;
	
	size_t bytes = target_count * sizeof(Token);

	cudaMemcpy(d_inputs, batch->inputs, bytes, cudaMemcpyHostToDevice);
	cudaMemcpy(d_targets, batch->targets, bytes, cudaMemcpyHostToDevice);

    Model_Forward_CUDA(model, d_inputs);
    Cross_Entropy_Forward_CUDA(model->logits, d_targets, target_count, d_loss);

    Cross_Entropy_Backward_CUDA(model->logits, d_targets, target_count, grad_logits);
    Model_Backward_CUDA(model, d_inputs, grad_logits);
	if(update_optimizer)
	{
		AdamW_Step_CUDA(optimizer, model, 1.0f / (float)GRADIENT_ACCUMULATION_STEPS);
		Model_Zero_Gradients_CUDA(model);
	}

	return cudaMemcpy(loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost);
}

cudaError_t Training_Run_CUDA(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps, int print_steps)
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
	
	Tensor grad_logits = {0};
    Tensor_Init_CUDA(&grad_logits, grad_shape, grad_strides);

	size_t target_count = model->config.batch_size * model->config.context_length;

	Token *d_inputs = NULL;
    Token *d_targets = NULL;
    float *d_loss = NULL;

    cudaMalloc((void **)&d_inputs, target_count * sizeof(Token));
    cudaMalloc((void **)&d_targets, target_count * sizeof(Token));
    cudaMalloc((void **)&d_loss, sizeof(float));

	struct timeval start;
	struct timeval end;
	Model_Zero_Gradients_CUDA(model);
	cudaDeviceSynchronize();
	gettimeofday(&start, NULL);
    for (size_t step = 0; step < steps; step++)
    {
        float loss;

        Dataset_Get_Batch(dataset, batch);
        Training_Step_CUDA(model, batch, optimizer, &grad_logits, d_inputs, d_targets, d_loss, &loss, (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0 || step + 1 == steps);
        if(print_steps)
			printf("step %zu | loss %.6f\n", step + 1, loss);
    }
	gettimeofday(&end, NULL);

	double elapsed = (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_usec - start.tv_usec) / 1000000.0;
	double tokens = (double)steps * (double)model->config.batch_size * (double)model->config.context_length;
	printf("\ntraining time: %.6f s\n", elapsed);
	if(elapsed > 0.0)
		printf("throughput: %.2f tokens/s\n", tokens / elapsed);

	cudaFree(d_inputs);
    cudaFree(d_targets);
    cudaFree(d_loss);

    Tensor_Free_CUDA(&grad_logits);

    DatasetBatch_Free(batch);

	return cudaSuccess;
}
