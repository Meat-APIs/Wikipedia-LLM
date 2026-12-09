#include "dataset.h"
#include "tokenizer.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int Compare_Names(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

Dataset *Dataset_Load(const char *directory, const Tokenizer *tokenizer)
{
    DIR *dir = opendir(directory);
    if (!dir) return NULL;
    Dataset *dataset = calloc(1, sizeof(Dataset));
    char **names = NULL;
    size_t count = 0;
    struct dirent *entry;
    if (!dataset) { closedir(dir); return NULL; }

    while ((entry = readdir(dir)) != NULL)
    {
        const char *name = entry->d_name;
        size_t n = strlen(name);
        if (name[0] == '.' || ((n < 8 || strcmp(name + n - 8, ".cluster") != 0) &&
             (n < 4 || strcmp(name + n - 4, ".txt") != 0)))
            continue;
        char **next = realloc(names, (count + 1) * sizeof(*names));
        if (!next) goto fail;
        names = next;
        names[count] = malloc(n + 1);
        if (!names[count]) goto fail;
        memcpy(names[count++], name, n + 1);
    }
    closedir(dir);
    dir = NULL;
    if (count > 1) qsort(names, count, sizeof(*names), Compare_Names);

    for (size_t i = 0; i < count; i++)
    {
        size_t path_size = strlen(directory) + strlen(names[i]) + 2;
        char *path = malloc(path_size);
        if (!path) goto fail;
        snprintf(path, path_size, "%s/%s", directory, names[i]);
        FILE *file = fopen(path, "rb");
        free(path);
        if (!file) goto fail;
        if (fseek(file, 0, SEEK_END) != 0) { fclose(file); goto fail; }
        long size = ftell(file);
        if (size < 0 || (uintmax_t)size >= SIZE_MAX / sizeof(Token))
        { fclose(file); goto fail; }
        rewind(file);
        size_t bytes = (size_t)size;
        if (!bytes) { fclose(file); continue; }
        char *text = malloc(bytes);
        Token *tokens = malloc((bytes + 1) * sizeof(Token));
        if (!text || !tokens || fread(text, 1, bytes, file) != bytes)
        { free(text); free(tokens); fclose(file); goto fail; }
        fclose(file);
        size_t n = Tokenizer_Encode(tokenizer, text, bytes, tokens);
        free(text);
        if (n && tokens[n - 1] != tokenizer->eos_token)
            tokens[n++] = tokenizer->eos_token;
        if (n > SIZE_MAX / sizeof(Token) - dataset->token_count)
        { free(tokens); goto fail; }
        Token *next = realloc(dataset->tokens, (dataset->token_count + n) * sizeof(Token));
        if (!next) { free(tokens); goto fail; }
        dataset->tokens = next;
        memcpy(next + dataset->token_count, tokens, n * sizeof(Token));
        dataset->token_count += n;
        for (size_t j = 0; j < n; j++)
            if (tokens[j] == tokenizer->eos_token) dataset->document_count++;
        free(tokens);
    }
    for (size_t i = 0; i < count; i++) free(names[i]);
    free(names);
    return dataset;

fail:
    if (dir) closedir(dir);
    for (size_t i = 0; i < count; i++) free(names[i]);
    free(names);
    Dataset_Free(dataset);
    return NULL;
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
