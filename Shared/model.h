#pragma once

#include <stddef.h>

#include "neural.h"
#include "transformer.h"

typedef struct
{
    size_t vocab_size;
    size_t context_length;
    size_t d_model;
    size_t num_layers;
    size_t num_heads;
    size_t d_ff;
    size_t batch_size;
    float learning_rate;
    float weight_decay;
    size_t max_steps;
} ModelConfiguration;

typedef struct
{
    ModelConfiguration config;
    Embedding token_embedding;
    Embedding position_embedding;
    TransformerBlock *blocks;
    TransformerBlockCache *block_caches;
    LayerNorm final_norm;
    Linear output_layer;

    Tensor *token_values;
    Tensor *position_values;
    Tensor *hidden;
    Tensor *normalized;
    Tensor *logits;
    Token *position_ids;
} Model;

#ifdef __cplusplus
extern "C" {
#endif

Model *Model_Create(const ModelConfiguration *config);
void Model_Free(Model *model);

Tensor *Model_Forward(Model *model, const Token *token_ids);
void Model_Backward(Model *model, const Token *token_ids, const Tensor *grad_logits);
void Model_Zero_Gradients(Model *model);

size_t Model_Parameter_Count(Model *model);
size_t Model_Parameter_Slots(Model *model);
Parameter *Model_Parameter_At(Model *model, size_t index);

int Model_Save(const Model *model, const char *filename);
int Model_Load(Model *model, const char *filename);

size_t Model_Generate(Model *model, const Token *prompt, size_t prompt_length, Token *generated, size_t max_tokens);

#ifdef __cplusplus
}
#endif
