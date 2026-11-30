#pragma once

#define PARTIAL_PARSED_DIRECTORY "../Training/Datasets/Partial"

#include "stdint.h"

char *Dataset_Load();
void  Dataset_Free();
char *Dataset_Get_Batch(uint64_t size);

