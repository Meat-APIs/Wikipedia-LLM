#pragma once

#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

#define PARTIAL_PARSED_DIRECTORY "../Training/Parsed/Partial"
#define FULL_PARSED_DIRECTORY "../Training/Parsed/Full"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
    Token *tokens;
    size_t document_count;
    size_t token_count;
    size_t position;
} Dataset;

typedef struct
{
    Token *inputs;
    Token *targets;
    size_t batch_size;
    size_t context_length;
} DatasetBatch;

Dataset *Dataset_Load(const char *directory, const Tokenizer *tokenizer);
void Dataset_Free(Dataset *dataset);

DatasetBatch *DatasetBatch_Create(size_t batch_size, size_t context_length);
void DatasetBatch_Free(DatasetBatch *batch);

void Dataset_Get_Batch(Dataset *dataset, DatasetBatch *batch);

#ifdef __cplusplus
}
#endif
