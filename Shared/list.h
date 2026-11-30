#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct 
{
    void *data;
    size_t count;
    size_t size;
} List;

List * List_Create(size_t size);

void List_Insert(List * list, void *data, size_t index);
void   List_Remove(size_t index);
List * List_Push(void *data);
void * List_Pop();
size_t    List_Size();
void List_Free(List *list);

List * List_Slice(List *list, size_t offset, size_t size);