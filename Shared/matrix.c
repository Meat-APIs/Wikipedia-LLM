#include "matrix.h"
#include <stdlib.h>

Matrix *Matrix_Create(size_t rows, size_t cols)
{
    Matrix *mat = malloc(sizeof(Matrix)); 

    mat->rows = rows;
	mat->row_stride = cols;
	mat->cols = cols;
    mat->data = calloc(rows * cols, sizeof(float));

    return mat;
}

float Matrix_Get(Matrix *mat, size_t row, size_t col)
{
    return mat->data[row * mat->row_stride + col];
}

void Matrix_Set(Matrix *mat, size_t row, size_t col, float value)
{
    mat->data[row * mat->row_stride + col] = value;
}

Matrix *Matrix_Add(Matrix *a, Matrix *b)
{
    Matrix *result = Matrix_Create(a->rows, a->cols);
    
    for (size_t i = 0; i < a->rows; i++)
		for (size_t j = 0; j < a->cols; j++)
			result->data[i * result->row_stride + j] = a->data[i * a->row_stride + j] + b->data[i * b->row_stride + j];
    
    return result;
}

Matrix *Matrix_Multiply(Matrix *a, Matrix *b)
{
    Matrix *result = Matrix_Create(a->rows, b->cols);

    for (size_t i = 0; i < a->rows; i++)
    {
        for (size_t j = 0; j < b->cols; j++)
        {
            for (size_t k = 0; k < a->cols; k++)
            {
                result->data[i * result->row_stride + j] += 
                    a->data[i * a->row_stride + k] *
                    b->data[k * b->row_stride + j];

            }
        }
    }

    return result;
}

Matrix *Matrix_Transpose(Matrix *a)
{
    Matrix *result = Matrix_Create(a->cols, a->rows);

    for (size_t i = 0; i < a->rows; i++)
    {
        for (size_t j = 0; j < a->cols; j++)
        {
            result->data[j * result->row_stride + i] =
                a->data[i * a->row_stride + j];
        }
    }
    return result;
}

int Matrix_Validate(Matrix *mat)
{
    return (mat && mat->data && mat->rows != 0 && mat->cols != 0 && mat->row_stride >= mat->cols);
}

void Matrix_Free(Matrix *matrix)
{
    free(matrix->data);
    free(matrix);
}
