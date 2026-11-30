#pragma once

#include <stdint.h>
#include <stddef.h>

typedef uint8_t Token;

struct Tokenizer 
{

} Tokenizer;

static struct Tokenizer Tokenizer_Manager;

typedef struct 
{
    uint32_t *data;
    size_t size;
    size_t capacity;
} TokenArray;

void Tokenizer_Init();

TokenArray *Tokenizer_Encode(char * buffer);
char *Tokenizer_Decode(TokenArray * tokens);