#pragma once

#include <stdint.h>
#include <stddef.h>

typedef struct
{
    void *data;
    size_t size;
} HashTable;

unsigned long Hash(unsigned char *str);