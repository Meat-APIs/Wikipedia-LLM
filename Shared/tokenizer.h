#pragma once

#include <stdint.h>
#include <stddef.h>

#define EOS_MARKER "<ENDOFTEXT>"
#define EOS_MARKER_LEN (sizeof(EOS_MARKER) - 1)

typedef uint16_t Token;

typedef struct
{
	size_t vocab_size;
	Token eos_token;
} Tokenizer;

#ifdef __cplusplus
extern "C" {
#endif

void Tokenizer_Init(Tokenizer *tokenizer);

size_t Tokenizer_Encode(const Tokenizer *tokenizer, const char *text, size_t text_len, Token *tokens);
size_t Tokenizer_Decode(const Tokenizer *tokenizer, const Token *tokens, size_t num_tokens, char *text);
int Tokenizer_Save(const Tokenizer *tokenizer, const char *filename);
int Tokenizer_Load(Tokenizer *tokenizer, const char *filename);

#ifdef __cplusplus
}
#endif
