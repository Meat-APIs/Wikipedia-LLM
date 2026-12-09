#include "optimizer.h"

#include <math.h>

void AdamW_Init(AdamW *optimizer, float learning_rate, float weight_decay)
{
    optimizer->learning_rate = learning_rate;
    optimizer->beta1 = 0.9f;
    optimizer->beta2 = 0.999f;
    optimizer->epsilon = 1e-8f;
    optimizer->weight_decay = weight_decay;
    optimizer->timestep = 0;
}

void AdamW_Step(AdamW *optimizer, Model *model, float gradient_scale)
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

        for (size_t value_index = 0; value_index < value_count; value_index++)
        {
            float gradient = parameter->gradient[value_index] * gradient_scale;
            float first = optimizer->beta1 * parameter->first_moment[value_index] + (1.0f - optimizer->beta1) * gradient;
            float second = optimizer->beta2 * parameter->second_moment[value_index] + (1.0f - optimizer->beta2) * gradient * gradient;
            float first_corrected = first / bias1;
            float second_corrected = second / bias2;

            parameter->first_moment[value_index] = first;
            parameter->second_moment[value_index] = second;
            parameter->value[value_index] -= optimizer->learning_rate * (first_corrected / (sqrtf(second_corrected) + optimizer->epsilon) + optimizer->weight_decay * parameter->value[value_index]);
        }
    }
}
