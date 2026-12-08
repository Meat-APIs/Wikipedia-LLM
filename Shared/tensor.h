#pragma once

#include <stdint.h>
#include <stddef.h>

#include "matrix.h"

typedef struct 
{
    float * data;
    size_t shape[4];
    size_t strides[4];
    size_t rank;
    size_t size;
} Tensor;

#ifdef __cplusplus
extern "C" {
#endif

Tensor *Tensor_Create(size_t shape[4], size_t stride[4]);

float Tensor_Get(Tensor *tensor, size_t index[4]);
void Tensor_Set(Tensor *tensor, size_t index[4], float value);

void Tensor_Zero(Tensor *tensor);
Tensor *Tensor_Copy(Tensor *tensor);

size_t Tensor_Index(Tensor *tensor, size_t index[4]);

Tensor Matrix_Tensor_View(const Matrix *matrix);

void Tensor_Free(Tensor *tensor);

#ifdef __cplusplus
}
#endif
