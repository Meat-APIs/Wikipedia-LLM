#include "parameter.h"

#include <stdlib.h>
#include <string.h>

int Parameter_Init(Parameter *parameter, size_t rows, size_t cols)
{
    parameter->rows = rows;
    parameter->cols = cols;

    size_t size = rows * cols;
    parameter->value = calloc(size, sizeof(float));
    parameter->gradient = calloc(size, sizeof(float));
    parameter->first_moment = calloc(size, sizeof(float));
    parameter->second_moment = calloc(size, sizeof(float));

    return 0;
}

void Parameter_Randomize(Parameter *parameter, float min, float max)
{
    for (size_t i = 0; i < parameter->rows * parameter->cols; i++)
    {
        parameter->value[i] = min + ((float)rand() / (float)RAND_MAX) * (max - min);
    }
}

void Parameter_Zero_Gradient(Parameter *parameter)
{
    memset(parameter->gradient, 0, parameter->rows * parameter->cols * sizeof(float));
}

void Parameter_Free(Parameter *parameter)
{
    free(parameter->value);
    free(parameter->gradient);
    free(parameter->first_moment);
    free(parameter->second_moment);
    free(parameter);
}