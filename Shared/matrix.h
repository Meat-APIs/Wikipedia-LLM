#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct 
{
    float *data;

    size_t rows;
    size_t cols;
	size_t row_stride;
} Matrix;

Matrix *Matrix_Create(size_t row, size_t cols);

float Matrix_Get(Matrix *mat, size_t row, size_t col);
void Matrix_Set(Matrix *mat, size_t row, size_t col, float value);

Matrix *Matrix_Add(Matrix *a, Matrix *b);
void Matrix_Multiply_Into(const Matrix *a, const Matrix *b, Matrix *out, int transpose_a, int transpose_b);
Matrix *Matrix_Multiply(Matrix *a, Matrix *b);
Matrix *Matrix_Transpose(Matrix *a);

int Matrix_Validate(Matrix *mat);

void Matrix_Free(Matrix *matrix);


