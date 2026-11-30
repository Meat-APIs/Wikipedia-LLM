#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct 
{
    void *data;

    size_t m;
    size_t n;
} Matrix;

Matrix *Matrix_Create(size_t m, size_t n);
void Matrix_Free(Matrix *matrix);


