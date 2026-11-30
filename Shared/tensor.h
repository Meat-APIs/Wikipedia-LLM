#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct 
{
    float * data;
    size_t shape[4];
    size_t strides[4];
    size_t rank;
    size_t size;
} Tensor;

Tensor *Tensor_Create(size_t shape[4], size_t stride[4]);

void Tensor_Free(Tensor *tensor);
