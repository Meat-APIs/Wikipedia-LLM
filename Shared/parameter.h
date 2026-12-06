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

Parameter *Parameter_Init(size_t rows, size_t cols);
void Parameter_Randomize(Parameter *parameter);
void Parameter_Zero_Gradient(Parameter *parameter);
void Parameter_Free(Parameter *parameter);