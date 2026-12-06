#include "dataset.h"
#include "tokenizer.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Dataset *Dataset_Load(const char *directory)
{
    DIR *dir = opendir(directory);
    Dataset *dataset;
    struct dirent *entry;

    dataset = calloc(1, sizeof(Dataset));

    while ((entry = readdir(dir)) != NULL) {
        size_t path_size;
        size_t file_start;
        size_t file_size;
        char *path;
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

        if (dataset->size + file_size + EOS_MARKER_LEN + 3 > MAX_DATASET_MEMORY) {
            fclose(file);
            break;
        }

        dataset->data = realloc(dataset->data, dataset->size + file_size + EOS_MARKER_LEN + 3);
        file_start = dataset->size;
        fread(dataset->data + dataset->size, 1, file_size, file);
        dataset->size += file_size;
        fclose(file);

        if (dataset->size >= EOS_MARKER_LEN &&
            strncmp(dataset->data + dataset->size - EOS_MARKER_LEN,
            EOS_MARKER, EOS_MARKER_LEN) == 0) 
        {
            dataset->data[dataset->size++] = '\n';
        }
        else if (dataset->size < EOS_MARKER_LEN + 1 ||
            strncmp(dataset->data + dataset->size - EOS_MARKER_LEN - 1,
            EOS_MARKER, EOS_MARKER_LEN) != 0 ||
            dataset->data[dataset->size - 1] != '\n')
        {
            if (dataset->size > file_start && dataset->data[dataset->size - 1] != '\n')
                dataset->data[dataset->size++] = '\n';

            memcpy(dataset->data + dataset->size, EOS_MARKER, EOS_MARKER_LEN);
            dataset->size += EOS_MARKER_LEN;
            dataset->data[dataset->size++] = '\n';
        }

        for (size_t index = file_start; index + EOS_MARKER_LEN < dataset->size; index++) {
            if ((index == 0 || dataset->data[index - 1] == '\n') &&
                strncmp(dataset->data + index, EOS_MARKER,
                        EOS_MARKER_LEN) == 0 &&
                dataset->data[index + EOS_MARKER_LEN] == '\n') 
            {
                dataset->document_count++;
            }
        }

        dataset->data[dataset->size] = '\0';
    }

    closedir(dir);
    return dataset;
}

void Dataset_Free(Dataset *dataset)
{
    free(dataset->data);
    free(dataset);
}

char *Dataset_Get_Batch(Dataset *dataset, size_t size)
{
    char *batch;

    batch = dataset->data + dataset->position;
    dataset->position += size;
    if (dataset->position > dataset->size)
        dataset->position = dataset->size;

    return batch;
}
