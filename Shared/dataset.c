#include "dataset.h"
#include "tokenizer.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Dataset *Dataset_Load(const char *directory, const Tokenizer *tokenizer)
{
    DIR *dir = opendir(directory);
    Dataset *dataset;
    struct dirent *entry;

    dataset = calloc(1, sizeof(Dataset));

    while ((entry = readdir(dir)) != NULL) {
        size_t path_size;
        size_t file_size;
        char *path;
        char *text;
        Token *tokens;
        size_t token_count;
        FILE *file;

        if (entry->d_name[0] == '.')
            continue;

        path_size = strlen(directory) + strlen(entry->d_name) + 2;
        path = malloc(path_size);
        snprintf(path, path_size, "%s/%s", directory, entry->d_name);
        file = fopen(path, "rb");
        free(path);
        if (file == NULL)
            continue;

        fseek(file, 0, SEEK_END);
        file_size = (size_t) ftell(file);
        rewind(file);

        text = malloc(file_size);
        fread(text, 1, file_size, file);
        fclose(file);

        tokens = malloc(file_size * sizeof(Token));
        token_count = Tokenizer_Encode(tokenizer, text, file_size, tokens);
        free(text);

        dataset->tokens = realloc(dataset->tokens, (dataset->token_count + token_count) * sizeof(Token));
        memcpy(dataset->tokens + dataset->token_count, tokens, token_count * sizeof(Token));
        dataset->token_count += token_count;
        free(tokens);

        for (size_t index = dataset->token_count - token_count; index < dataset->token_count; index++)
        {
            if (dataset->tokens[index] == tokenizer->eos_token)
                dataset->document_count++;
        }

        if (token_count > 0 && dataset->tokens[dataset->token_count - 1] != tokenizer->eos_token)
        {
            dataset->tokens = realloc(dataset->tokens, (dataset->token_count + 1) * sizeof(Token));
            dataset->tokens[dataset->token_count++] = tokenizer->eos_token;
            dataset->document_count++;
        }
    }

    closedir(dir);
    return dataset;
}

void Dataset_Free(Dataset *dataset)
{
    free(dataset->tokens);
    free(dataset);
}

DatasetBatch *DatasetBatch_Create(size_t batch_size, size_t context_length)
{
    DatasetBatch *batch = malloc(sizeof(DatasetBatch));
    size_t token_count = batch_size * context_length;

    batch->inputs = malloc(token_count * sizeof(Token));
    batch->targets = malloc(token_count * sizeof(Token));
    batch->batch_size = batch_size;
    batch->context_length = context_length;

    return batch;
}

void DatasetBatch_Free(DatasetBatch *batch)
{
    free(batch->inputs);
    free(batch->targets);
    free(batch);
}

void Dataset_Get_Batch(Dataset *dataset, DatasetBatch *batch)
{
    size_t token_count = batch->batch_size * batch->context_length;

    for (size_t index = 0; index < token_count; index++)
    {
        size_t input_position = (dataset->position + index) % (dataset->token_count - 1);
        batch->inputs[index] = dataset->tokens[input_position];
        batch->targets[index] = dataset->tokens[input_position + 1];
    }

    dataset->position = (dataset->position + token_count) % (dataset->token_count - 1);
}
