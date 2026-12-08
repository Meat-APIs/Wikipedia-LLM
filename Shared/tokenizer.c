#include "tokenizer.h"

#include <stdio.h>
#include <string.h>

void Tokenizer_Init(Tokenizer *tokenizer)
{
	tokenizer->vocab_size = 257;
	tokenizer->eos_token = 256;
}

size_t Tokenizer_Encode(const Tokenizer *tokenizer, const char *text, size_t text_len, Token *tokens)
{
	size_t i = 0;
	size_t count = 0;

	while(i < text_len)
	{
		if(text_len - i >= EOS_MARKER_LEN && memcmp(text + i, EOS_MARKER, EOS_MARKER_LEN) == 0)
		{
			tokens[count++] = tokenizer->eos_token;
			i += EOS_MARKER_LEN;
		}
		else
		{
			tokens[count++] = (unsigned char)text[i];
			i++;
		}
	}

	return count;
}


size_t Tokenizer_Decode(const Tokenizer *tokenizer, const Token *tokens, size_t num_tokens, char *text)
{
	size_t count = 0;
	for(size_t i = 0; i < num_tokens; i++)
	{
		if(tokens[i] == tokenizer->eos_token)
		{
			memcpy(text + count, EOS_MARKER, EOS_MARKER_LEN);
			count += EOS_MARKER_LEN;
		}
		else
		{
			((unsigned char*)text)[count++] = (unsigned char)tokens[i];
		}
	}

	text[count] = '\0';

	return count;
}

int Tokenizer_Save(const Tokenizer *tokenizer, const char *filename)
{
	FILE *file = fopen(filename, "w");
	if(!file)
		return -1;
	

	int result = fprintf(file, "%zu %u\n", tokenizer->vocab_size, tokenizer->eos_token);
	
	fclose(file);

	return result < 0 ? -1 : 0;
}

int Tokenizer_Load(Tokenizer *tokenizer, const char *filename)
{
    unsigned int eos_token;
    FILE *file = fopen(filename, "r");
    if (!file)
        return -1;

    int result = fscanf(file, "%zu %u", &tokenizer->vocab_size, &eos_token);

    fclose(file);

    if (result != 2 || eos_token > UINT16_MAX || tokenizer->vocab_size > UINT16_MAX + 1U)
        return -1;

    tokenizer->eos_token = (Token)eos_token;
    return 0;
}
