#pragma once

#include <stddef.h>
#include <stdint.h>

#define PARTIAL_PARSED_DIRECTORY "../Training/Parsed/Partial"
#define FULL_PARSED_DIRECTORY "../Training/Parsed/Full"

#define MAX_DATASET_MEMORY UINT64_C(4294967296)

typedef struct
{
    char *data;
    size_t document_count;
    size_t size;
    size_t position;
} Dataset;

Dataset *Dataset_Load(const char *directory);
void Dataset_Free(Dataset *dataset);
char *Dataset_Get_Batch(Dataset *dataset, size_t size);

