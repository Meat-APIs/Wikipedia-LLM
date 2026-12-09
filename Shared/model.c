#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Tensor *Model_Create_Activation(const ModelConfiguration *config, size_t feature_count)
{
    size_t shape[4] = {
        config->batch_size, config->context_length, feature_count, 0
    };
    size_t strides[4] = {
        config->context_length * feature_count, feature_count, 1, 0
    };

    return Tensor_Create(shape, strides);
}

Model *Model_Create(const ModelConfiguration *config)
{
    Model *model = malloc(sizeof(Model));
    size_t token_count = config->batch_size * config->context_length;

    model->config = *config;
    Embedding_Init(&model->token_embedding, config->vocab_size, config->d_model);
    Embedding_Init(&model->position_embedding, config->context_length, config->d_model);
    model->blocks = calloc(config->num_layers, sizeof(TransformerBlock));
    model->block_caches = calloc(config->num_layers, sizeof(TransformerBlockCache));

    for (size_t index = 0; index < config->num_layers; index++)
    {
        TransformerBlock_Init(&model->blocks[index], config->d_model, config->num_heads, config->d_ff);
        TransformerBlockCache_Init(&model->block_caches[index], config->batch_size, config->context_length, config->d_model, config->num_heads, config->d_ff);
    }

    LayerNorm_Init(&model->final_norm, config->d_model, 1e-5f);
    Linear_Init(&model->output_layer, config->d_model, config->vocab_size);

    model->token_values = Model_Create_Activation(config, config->d_model);
    model->position_values = Model_Create_Activation(config, config->d_model);
    model->hidden = Model_Create_Activation(config, config->d_model);
    model->normalized = Model_Create_Activation(config, config->d_model);
    model->logits = Model_Create_Activation(config, config->vocab_size);
    model->position_ids = malloc(token_count * sizeof(Token));

    for (size_t batch = 0; batch < config->batch_size; batch++)
    {
        for (size_t position = 0; position < config->context_length; position++)
        {
            model->position_ids[batch * config->context_length + position] = (Token)position;
        }
    }

    return model;
}

Tensor *Model_Forward(Model *model, const Token *token_ids)
{
    size_t token_count = model->config.batch_size * model->config.context_length;
    const Tensor *block_input = model->hidden;

    Embedding_Forward(&model->token_embedding, token_ids, token_count, model->token_values);
    Embedding_Forward(&model->position_embedding, model->position_ids, token_count, model->position_values);

    for (size_t index = 0; index < token_count * model->config.d_model; index++)
    {
        model->hidden->data[index] = model->token_values->data[index] + model->position_values->data[index];
    }

    for (size_t index = 0; index < model->config.num_layers; index++)
    {
        TransformerBlock_Forward(&model->blocks[index], block_input, model->block_caches[index].output, &model->block_caches[index]);
        block_input = model->block_caches[index].output;
    }

    LayerNorm_Forward(&model->final_norm, block_input, model->normalized);
    Linear_Forward(&model->output_layer, model->normalized, model->logits);

    return model->logits;
}

void Model_Backward(Model *model, const Token *token_ids, const Tensor *grad_logits)
{
    size_t shape[4] = {
        model->config.batch_size,
        model->config.context_length,
        model->config.d_model,
        0
    };

    size_t strides[4] = {
        model->config.context_length * model->config.d_model,
        model->config.d_model,
        1,
        0
    };

    Tensor *grad_normalized = Tensor_Create(shape, strides);
    Tensor *grad_block = Tensor_Create(shape, strides);
    Tensor *next_grad;
    const Tensor *block_input;
    size_t token_count = model->config.batch_size * model->config.context_length;

    Linear_Backward(&model->output_layer, model->normalized, grad_logits, grad_normalized);
    LayerNorm_Backward(&model->final_norm, model->config.num_layers == 0 ? model->hidden : model->block_caches[model->config.num_layers - 1].output, grad_normalized, grad_block);

    for (size_t index = model->config.num_layers; index > 0; index--)
    {
        size_t block_index = index - 1;
        block_input = block_index == 0 ? model->hidden : model->block_caches[block_index - 1].output;
        next_grad = Tensor_Create(shape, strides);
        TransformerBlock_Backward(&model->blocks[block_index], block_input, grad_block, next_grad, &model->block_caches[block_index]);
        Tensor_Free(grad_block);
        grad_block = next_grad;
    }

    Embedding_Backward(&model->token_embedding, token_ids, token_count, grad_block);
    Embedding_Backward(&model->position_embedding, model->position_ids, token_count, grad_block);

    Tensor_Free(grad_normalized);
    Tensor_Free(grad_block);
}

size_t Model_Parameter_Slots(Model *model)
{
    return 6 + model->config.num_layers * 16;
}

size_t Model_Parameter_Count(Model *model)
{
    size_t count = 0;

    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        count += parameter->rows * parameter->cols;
    }

    return count;
}

Parameter *Model_Parameter_At(Model *model, size_t index)
{
    Parameter *base[] = {
        &model->token_embedding.embeddings,
        &model->position_embedding.embeddings,
        &model->final_norm.gamma,
        &model->final_norm.beta,
        &model->output_layer.weights,
        &model->output_layer.bias
    };

    if (index < 6)
        return base[index];

    index -= 6;
    TransformerBlock *block = &model->blocks[index / 16];
    Parameter *block_parameters[] = {
        &block->attention_norm.gamma,
        &block->attention_norm.beta,
        &block->attention.query.weights,
        &block->attention.query.bias,
        &block->attention.key.weights,
        &block->attention.key.bias,
        &block->attention.value.weights,
        &block->attention.value.bias,
        &block->attention.output.weights,
        &block->attention.output.bias,
        &block->feedforward_norm.gamma,
        &block->feedforward_norm.beta,
        &block->feedforward.first_layer.weights,
        &block->feedforward.first_layer.bias,
        &block->feedforward.second_layer.weights,
        &block->feedforward.second_layer.bias
    };

    return block_parameters[index % 16];
}

void Model_Zero_Gradients(Model *model)
{
    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
        Parameter_Zero_Gradient(Model_Parameter_At(model, index));
}

void Model_Free(Model *model)
{
    for (size_t index = 0; index < model->config.num_layers; index++)
    {
        TransformerBlock_Free(&model->blocks[index]);
        TransformerBlockCache_Free(&model->block_caches[index]);
    }

    Embedding_Free(&model->token_embedding);
    Embedding_Free(&model->position_embedding);
    LayerNorm_Free(&model->final_norm);
    Linear_Free(&model->output_layer);

    free(model->blocks);
    free(model->block_caches);
    free(model->position_ids);
    Tensor_Free(model->token_values);
    Tensor_Free(model->position_values);
    Tensor_Free(model->hidden);
    Tensor_Free(model->normalized);
    Tensor_Free(model->logits);
    free(model);
}

int Model_Save(const Model *model, const char *filename)
{
    FILE *file = fopen(filename, "wb");
    if (!file) return -1;
    size_t parameter_slots = Model_Parameter_Slots((Model *)model);

    if (fwrite(BPE_FINGERPRINT, 1, sizeof(BPE_FINGERPRINT), file) != sizeof(BPE_FINGERPRINT) || fwrite(&model->config, sizeof(model->config), 1, file) != 1 || fwrite(&parameter_slots, sizeof(parameter_slots), 1, file) != 1)
    {
        fclose(file);
        return -1;
    }

    for (size_t index = 0; index < parameter_slots; index++)
    {
        Parameter *parameter = Model_Parameter_At((Model *)model, index);
        size_t value_count = parameter->rows * parameter->cols;

        if (fwrite(&parameter->rows, sizeof(parameter->rows), 1, file) != 1 || fwrite(&parameter->cols, sizeof(parameter->cols), 1, file) != 1 || fwrite(parameter->value, sizeof(float), value_count, file) != value_count)
        {
            fclose(file);
            return -1;
        }
    }

    fclose(file);
    return 0;
}

int Model_Load(Model *model, const char *filename)
{
    FILE *file = fopen(filename, "rb");
    if (!file) return -1;
    ModelConfiguration config;
    size_t parameter_slots;

    char fingerprint[sizeof(BPE_FINGERPRINT)];
    if (fread(fingerprint, 1, sizeof(fingerprint), file) != sizeof(fingerprint) ||
        memcmp(fingerprint, BPE_FINGERPRINT, sizeof(fingerprint)) != 0 || fread(&config, sizeof(config), 1, file) != 1 || fread(&parameter_slots, sizeof(parameter_slots), 1, file) != 1)
    {
        fclose(file);
        return -1;
    }
    if (config.vocab_size != model->config.vocab_size ||
        config.context_length != model->config.context_length ||
        config.d_model != model->config.d_model ||
        config.num_layers != model->config.num_layers ||
        config.num_heads != model->config.num_heads ||
        config.d_ff != model->config.d_ff ||
        parameter_slots != Model_Parameter_Slots(model))
    {
        fclose(file);
        return -1;
    }

    for (size_t index = 0; index < parameter_slots; index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        size_t rows;
        size_t cols;

        if (fread(&rows, sizeof(rows), 1, file) != 1 ||
            fread(&cols, sizeof(cols), 1, file) != 1 ||
            rows != parameter->rows ||
            cols != parameter->cols ||
            fread(parameter->value, sizeof(float), rows * cols, file) !=
            rows * cols)
        {
            fclose(file);
            return -1;
        }
    }

    fclose(file);
    return 0;
}

size_t Model_Generate(Model *model, const Token *prompt,
    size_t prompt_length, Token *generated, size_t max_tokens)
{
    size_t context_length = model->config.context_length;
    size_t model_token_count = model->config.batch_size * context_length;
    Token *context = malloc(model_token_count * sizeof(Token));
    Token *history = malloc((prompt_length + max_tokens) * sizeof(Token));
    size_t history_length = prompt_length;
    size_t generated_count = 0;

    memcpy(history, prompt, prompt_length * sizeof(Token));

    while (generated_count < max_tokens)
    {
        size_t context_used = history_length < context_length ? history_length : context_length;
        size_t history_start = history_length - context_used;
        size_t last_position = context_used - 1;
        Tensor *logits;
        float best_logit;
        Token next_token = 0;

        memset(context, 0, model_token_count * sizeof(Token));
        for (size_t batch = 0; batch < model->config.batch_size; batch++)
        {
            memcpy(context + batch * context_length, history + history_start, context_used * sizeof(Token));
        }

        logits = Model_Forward(model, context);
        best_logit = logits->data[last_position * model->config.vocab_size];

        for (size_t token = 1; token < model->config.vocab_size; token++)
        {
            float value = logits->data[last_position * model->config.vocab_size + token];

            if (value > best_logit)
            {
                best_logit = value;
                next_token = token;
            }
        }

        if (next_token == TOKENIZER_EOS_TOKEN)
            break;

        generated[generated_count++] = next_token;
        history[history_length++] = next_token;
    }

    free(context);
    free(history);
    return generated_count;
}
