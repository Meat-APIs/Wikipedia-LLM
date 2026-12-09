#include "tokenizer.h"

#include <stdio.h>
#include <string.h>

/* The vocabulary is immutable and identical in every backend and MPI rank. */
#include "bpe_tables.h"

#define FIRST_MERGE (TOKENIZER_EOS_TOKEN + 1)

void Tokenizer_Init(Tokenizer *tokenizer)
{
    tokenizer->vocab_size = BPE_VOCAB_SIZE;
    tokenizer->eos_token = TOKENIZER_EOS_TOKEN;
}

static int Is_Space(unsigned char c)
{
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static int Is_EOS(const char *text, size_t remaining)
{
    return remaining >= EOS_MARKER_LEN && memcmp(text, EOS_MARKER, EOS_MARKER_LEN) == 0;
}

/* Lower token IDs are earlier, higher-priority merges. */
static unsigned int Merge_Rank(Token a, Token b)
{
    size_t lo = 0, hi = BPE_VOCAB_SIZE - FIRST_MERGE;
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        const Token *pair = bpe_lookup[mid];
        if (pair[0] < a || (pair[0] == a && pair[1] < b))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < BPE_VOCAB_SIZE - FIRST_MERGE && bpe_lookup[lo][0] == a && bpe_lookup[lo][1] == b)
        return bpe_lookup[lo][2];
    return UINT16_MAX + 1U;
}

static size_t Encode_Piece(const char *text, size_t len, Token *out)
{
    Token work[BPE_MAX_PIECE];
    for (size_t i = 0; i < len; i++)
        work[i] = (unsigned char)text[i];
    while (len > 1)
    {
        unsigned int best = UINT16_MAX + 1U;
        for (size_t i = 0; i + 1 < len; i++)
        {
            unsigned int rank = Merge_Rank(work[i], work[i + 1]);
            if (rank < best)
                best = rank;
        }
        if (best > UINT16_MAX)
            break;
        const Token *pair = bpe_merges[best - FIRST_MERGE];
        size_t n = 0;
        for (size_t i = 0; i < len; )
        {
            if (i + 1 < len && work[i] == pair[0] && work[i + 1] == pair[1])
            {
                work[n++] = (Token)best;
                i += 2;
            }
            else
                work[n++] = work[i++];
        }
        len = n;
    }
    memcpy(out, work, len * sizeof(Token));
    return len;
}

size_t Tokenizer_Encode(const Tokenizer *tokenizer, const char *text, size_t text_len, Token *tokens)
{
    size_t i = 0, count = 0;
    while (i < text_len)
    {
        if (Is_EOS(text + i, text_len - i))
        {
            tokens[count++] = tokenizer->eos_token;
            i += EOS_MARKER_LEN;
            continue;
        }
        size_t end = i;
        int space = Is_Space((unsigned char)text[i]);
        if (text[i] == ' ' && i + 1 < text_len &&
            !Is_Space((unsigned char)text[i + 1]) && !Is_EOS(text + i + 1, text_len - i - 1))
        {
            end++;
            space = 0;
        }
        while (end < text_len && Is_Space((unsigned char)text[end]) == space &&
               !Is_EOS(text + end, text_len - end))
            end++;
        while (i < end)
        {
            size_t len = end - i;
            if (len > BPE_MAX_PIECE) len = BPE_MAX_PIECE;
            count += Encode_Piece(text + i, len, tokens + count);
            i += len;
        }
    }
    return count;
}

static size_t Decode_Token(Token token, char *out)
{
    if (token < TOKENIZER_EOS_TOKEN)
    {
        ((unsigned char *)out)[0] = (unsigned char)token;
        return 1;
    }
    if (token == TOKENIZER_EOS_TOKEN)
    {
        memcpy(out, EOS_MARKER, EOS_MARKER_LEN);
        return EOS_MARKER_LEN;
    }
    const Token *pair = bpe_merges[token - FIRST_MERGE];
    size_t n = Decode_Token(pair[0], out);
    return n + Decode_Token(pair[1], out + n);
}

size_t Tokenizer_Decode(const Tokenizer *tokenizer, const Token *tokens, size_t num_tokens, char *text)
{
    size_t count = 0;
    for (size_t i = 0; i < num_tokens; i++)
    {
        if (tokens[i] >= tokenizer->vocab_size)
        {
            text[0] = '\0';
            return SIZE_MAX;
        }
        count += Decode_Token(tokens[i], text + count);
    }
    text[count] = '\0';
    return count;
}

int Tokenizer_Save(const Tokenizer *tokenizer, const char *filename)
{
    if (tokenizer->vocab_size != BPE_VOCAB_SIZE || tokenizer->eos_token != TOKENIZER_EOS_TOKEN)
        return -1;
    FILE *file = fopen(filename, "w");
    if (!file) return -1;
    int result = fprintf(file, "WIKI-BPE-1\n");
    for (size_t i = 0; result >= 0 && i < BPE_VOCAB_SIZE - FIRST_MERGE; i++)
        result = fprintf(file, "%u %u\n", (unsigned)bpe_merges[i][0], (unsigned)bpe_merges[i][1]);
    int close_result = fclose(file);
    return result < 0 || close_result != 0 ? -1 : 0;
}

int Tokenizer_Load(Tokenizer *tokenizer, const char *filename)
{
    /* This build uses one compiled vocabulary; reject a different merge table. */
    FILE *file = fopen(filename, "r");
    if (!file) return -1;
    char magic[32];
    int ok = fscanf(file, "%31s", magic) == 1 && strcmp(magic, "WIKI-BPE-1") == 0;
    for (size_t i = 0; ok && i < BPE_VOCAB_SIZE - FIRST_MERGE; i++)
    {
        unsigned a, b;
        ok = fscanf(file, "%u %u", &a, &b) == 2 && a == bpe_merges[i][0] && b == bpe_merges[i][1];
    }
    char extra;
    if (ok && fscanf(file, " %c", &extra) != EOF) ok = 0;
    fclose(file);
    if (!ok) return -1;
    Tokenizer_Init(tokenizer);
    return 0;
}
