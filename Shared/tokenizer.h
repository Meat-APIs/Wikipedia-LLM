#pragma once

#include <stdint.h>
#include <stddef.h>

#define EOS_MARKER "<ENDOFTEXT>"
#define EOS_MARKER_LEN (sizeof(EOS_MARKER) - 1)

typedef uint32_t Token;

struct Tokenizer 
{
	size_t vocab_size;
	uint32_t eos_token;
} Tokenizer;

void Tokenizer_Init(Tokenizer *tokenizer);

size_t Tokenizer_Encode(const Tokenizer *tokenizer, const char *text, size_t text_len, uint32_t *tokens);

size_t Tokenizer_Decode(const Tokenizer *tokenizer, const uint32_t *tokens, size_t num_tokens, char *text);

int Tokenizer_Save(const Tokenizer *tokenizer, const char *filename);

int Tokenizer_Load(Tokenizer *tokenizer, const char *filename);
