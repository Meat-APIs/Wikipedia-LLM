#include "matrix.h"
#include <stdlib.h>

Matrix *Matrix_Create(size_t row, size_t cols)
{
    Matrix *mat = malloc(sizeof(Matrix)); 

    mat->row = row;
    mat->cols = cols;
    mat->data = calloc(row * cols, sizeof(float));

    return mat;
}

float Matrix_Get(Matrix *mat, size_t row, size_t col)
{
    return mat->data[col * mat->row + row];
}

void Matrix_Set(Matrix *mat, size_t row, size_t col, float value)
{
    mat->data[col * mat->row + row] = value;
}

Matrix *Matrix_Add(Matrix *a, Matrix *b)
{
    Matrix *result = Matrix_Create(a->row, a->cols);
    
    for (int i = 0; i < a->row * a->cols; i++)
        result->data[i] = a->data[i] + b->data[i];
    
    return result;
}

Matrix *Matrix_Multiply(Matrix *a, Matrix *b)
{
    Matrix *result = Matrix_Create(a->row, b->cols);

    for (int i = 0; i < a->row; i++)
    {
        for (int j = 0; j < b->cols; j++)
        {
            for (int k = 0; k < a->cols; k++)
            {
                result->data[j * result->row + i] += 
                    a->data[k * a->row + i] *
                    b->data[j * b->row + k];

            }
        }
    }

    return result;
}

Matrix *Matrix_Transpose(Matrix *a)
{
    Matrix *result = Matrix_Create(a->cols, a->row);

    for (int i = 0; i < a->row; i++)
    {
        for (int j = 0; j < a->cols; j++)
        {
            result->data[i * result->row + j] =
                a->data[j * a->row + i];
        }
    }
    return result;
}

int Matrix_Validate(Matrix *mat)
{
    return (mat && mat->data && mat->row != 0 && mat->cols != 0);
}

void Matrix_Free(Matrix *matrix)
{
    free(matrix->data);
    free(matrix);
}
