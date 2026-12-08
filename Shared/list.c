#include "list.h"

#include <stdlib.h>
#include "string.h"

List *List_Create(size_t size)
{
    List *temp = malloc(sizeof(List));
    temp->count = 0;
    temp->size = size;
    temp->data = calloc(size, sizeof(void *));

    return temp;
}

void List_Expand(List *list, float new_size)
{
    size_t old_size = list->size;
    size_t expanded_size = (size_t)(new_size * old_size);

    if (expanded_size <= old_size)
        expanded_size = old_size + 1;

    list->data = realloc(list->data, expanded_size * sizeof(void *));
    list->size = expanded_size;
    memset(list->data + old_size, 0, (expanded_size - old_size) * sizeof(void *));
}

void List_Insert(List *list, void *data, size_t index)
{
    if (!list->data[index] && data)
        list->count++;
    else if (list->data[index] && !data)
        list->count--;

    list->data[index] = data;
}

void List_Remove(List *list, size_t index)
{
    if (list->data[index])
        list->count--;
    list->data[index] = NULL;
    
}

void List_Push(List *list, void *data)
{
    if (list->count >= list->size)
    {
        List_Expand(list, 1.5);
    }

    void **empty = list->data;

    while (*empty != NULL)
    {
        empty++;
    }

    *empty = data;
    list->count++;
}

void *List_Pop(List *list)
{
    for (size_t index = list->size; index > 0; index--)
    {
        if (list->data[index - 1] != NULL)
        {
            void *temp = list->data[index - 1];
            list->data[index - 1] = NULL;
            list->count--;

            return temp;
        }
    }

    return NULL;
}

void List_Free(List *list)
{
    free(list->data);
    free(list);
}

void List_Recount(List *list)
{
    list->count = 0;
    for (size_t i = 0; i < list->size; i++)
    {
        if (list->data[i] != NULL)
            list->count++;
    }
}

List *List_Slice(List *list, size_t offset, size_t size)
{
    List *rtr = List_Create(size);
    rtr->size = size;
    memcpy(rtr->data, list->data + offset, size * sizeof(void*));
    List_Recount(rtr);
    return rtr;
}


