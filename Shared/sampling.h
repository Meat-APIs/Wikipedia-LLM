#ifndef SAMPLING_H
#define SAMPLING_H

#include <math.h>
#include <stdlib.h>
#include "tokenizer.h"

static inline Token Sample_Token(const float *logits, size_t vocab_size, float temperature)
{
    float max_logit = logits[0];
    Token best_token = 0;

    for (size_t i = 1; i < vocab_size; i++)
    {
        if (logits[i] > max_logit)
        {
            max_logit = logits[i];
            best_token = (Token)i;
        }
    }

    // Temperature of zero falls back to greedy sampling
    if (temperature <= 0.0f)
        return best_token;

    double sum = 0.0;

    for (size_t i = 0; i < vocab_size; i++)
    {
        sum += expf((logits[i] - max_logit) / temperature);
    }

    double r = ((double)rand() / (RAND_MAX + 1.0)) * sum;

    double cumulative = 0.0;

    for (size_t i = 0; i < vocab_size; i++)
    {
        cumulative += expf(
            (logits[i] - max_logit) / temperature
        );

        if (r < cumulative)
            return (Token)i;
    }

    return best_token;
}

#endif
