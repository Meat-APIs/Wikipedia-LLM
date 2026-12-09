#include <cuda_runtime.h>
#include <math.h>

#include "cuda_common.h"
#include "optimizer.h"
#include "optimizer_cuda.h"

__global__ void AdamW_Step_Kernel(
	float *value,
	const float *gradient,
	float *first_moment,
	float *second_moment,
	size_t value_count,
	float learning_rate,
	float beta1,
	float beta2,
	float epsilon,
	float weight_decay,
	float bias1,
	float bias2,
	float gradient_scale
) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;

	if(i < value_count) {
		float g = gradient[i] * gradient_scale;
		float first = beta1 * first_moment[i] + (1.0f - beta1) * g;
		float second = beta2 * second_moment[i] + (1.0f - beta2) * g * g;

		float first_corrected = first / bias1;
		float second_corrected = second / bias2;

		first_moment[i] = first;
		second_moment[i] = second;
		value[i] -= learning_rate * (first_corrected / (sqrtf(second_corrected) + epsilon) + weight_decay * value[i]);
	}
}

void AdamW_Step_CUDA(AdamW *optimizer, Model *model, float gradient_scale)
{
	float bias1;
    float bias2;

    optimizer->timestep++;
    bias1 = 1.0f - powf(optimizer->beta1, (float)optimizer->timestep);
    bias2 = 1.0f - powf(optimizer->beta2, (float)optimizer->timestep);

    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        size_t value_count = parameter->rows * parameter->cols;

		int threads = CUDA_N_THREADS;
        int blocks = (value_count + threads - 1) / threads;

		AdamW_Step_Kernel<<<blocks, threads>>>(
            parameter->value,
            parameter->gradient,
            parameter->first_moment,
            parameter->second_moment,
            value_count,
            optimizer->learning_rate,
            optimizer->beta1,
            optimizer->beta2,
            optimizer->epsilon,
            optimizer->weight_decay,
            bias1,
            bias2,
			gradient_scale
        );
    }
}
