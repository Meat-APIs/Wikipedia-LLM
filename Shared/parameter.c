#include "parameter.h"

#include <stdlib.h>
#include "string.h"

Parameter *Parameter_Init(size_t rows, size_t cols)
{
    Parameter *parameter = malloc(sizeof(Parameter));
    parameter->rows = rows;
    parameter->cols = cols;

    size_t size = rows * cols;
    parameter->value = calloc(size, sizeof(float));
    parameter->gradient = calloc(size, sizeof(float));
    parameter->first_moment = calloc(size, sizeof(float));
    parameter->second_moment = calloc(size, sizeof(float));

    return parameter;
}

void Parameter_Randomize(Parameter *parameter)
{
    for (int i = 0; i < parameter->rows * parameter->cols; i++)
    {
        parameter->value[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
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