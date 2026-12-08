#include "tensor.h"

#include <stdlib.h>
#include "string.h"

Tensor *Tensor_Create(size_t shape[4], size_t strides[4])
{
	Tensor *tensor = malloc(sizeof(Tensor));
	tensor->rank = 0;
	tensor->size = 1;

	for (size_t i = 0; i < 4; i++)
	{
		tensor->shape[i] = shape[i];
		tensor->strides[i] = strides[i];
		if (shape[i] != 0)
		{
			tensor->rank++;
			tensor->size *= shape[i];
		}
	}

	tensor->data = calloc(tensor->size, sizeof(float));

	return tensor;
}

float Tensor_Get(Tensor *tensor, size_t index[4])
{
	return tensor->data[Tensor_Index(tensor, index)];
}

void Tensor_Set(Tensor *tensor, size_t index[4], float value)
{
	tensor->data[Tensor_Index(tensor, index)] = value;
}

void Tensor_Zero(Tensor *tensor)
{
	memset(tensor->data, 0, tensor->size * sizeof(float));
}

Tensor *Tensor_Copy(Tensor *tensor)
{
	Tensor *copy = Tensor_Create(tensor->shape, tensor->strides);
	memcpy(copy->data, tensor->data, tensor->size * sizeof(float));

	return copy;
}

size_t Tensor_Index(Tensor *tensor, size_t index[4])
{
	size_t result = 0;
	for (size_t i = 0; i < tensor->rank; i++)
	{
		result += index[i] * tensor->strides[i];
	}

	return result;
}

static Tensor Matrix_Tensor_View(const Matrix *matrix) {
	Tensor out = {
		matrix->data,
		{matrix->rows, matrix->cols, 0, 0},
		{matrix->row_stride, 1, 0, 0},
		2,
		matrix->rows * matrix->cols
	};

	return out;
}

void Tensor_Free(Tensor *tensor)
{
	free(tensor->data);
	free(tensor);
}
