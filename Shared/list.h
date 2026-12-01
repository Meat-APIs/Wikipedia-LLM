#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct 
{
    void **data;
    size_t count;
    size_t size;
} List;

List * List_Create(size_t size);

void List_Insert(List * list, void *data, size_t index);
void List_Remove(List *list, size_t index);
void List_Expand(List *list, float new_size);
void List_Push(List *list, void *data);
void *List_Pop(List *list);
void List_Free(List *list);

void List_Recount(List *list);
List * List_Slice(List *list, size_t offset, size_t size);