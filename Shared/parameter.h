#pragma once

#include <stddef.h>

typedef struct {
    size_t rows;
    size_t cols;
    float *value;
    float *gradient;
    float *first_moment;
    float *second_moment;
} Parameter;

int Parameter_Init(Parameter *parameter, size_t rows, size_t cols);
void Parameter_Randomize(Parameter *parameter, float min, float max);
void Parameter_Zero_Gradient(Parameter *parameter);
void Parameter_Free(Parameter *parameter);