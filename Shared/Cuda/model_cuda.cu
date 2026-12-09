#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "model_cuda.h"
#include "tensor_cuda.h"
#include "parameter_cuda.h"
#include "neural_cuda.h"
#include "transformer_cuda.h"

static cudaError_t Model_Create_Activation_CUDA(const ModelConfiguration *config, size_t feature_count, Tensor *output)
{
	size_t shape[4] = {config->batch_size, config->context_length, feature_count, 0};
	size_t strides[4] = {config->context_length * feature_count, feature_count, 1, 0};
	
	return Tensor_Init_CUDA(output, shape, strides);
}

cudaError_t Model_Create_CUDA(Model **output, const ModelConfiguration *config)
{
	Model *model = (Model *)calloc(1, sizeof(Model));

	size_t token_count = config->batch_size * config->context_length;

	model->config = *config;
	Embedding_Init_CUDA(&model->token_embedding, config->vocab_size, config->d_model);
	Embedding_Init_CUDA(&model->position_embedding, config->context_length, config->d_model);
	model->blocks = (TransformerBlock *)calloc(config->num_layers, sizeof(TransformerBlock));
	model->block_caches = (TransformerBlockCache *)calloc(config->num_layers, sizeof(TransformerBlockCache));

	for(size_t i = 0; i < config->num_layers; i++)
	{
		TransformerBlock_Init_CUDA(&model->blocks[i], config->d_model, config->num_heads, config->d_ff);
        TransformerBlockCache_Init_CUDA(&model->block_caches[i], config->batch_size, config->context_length, config->d_model, config->num_heads, config->d_ff);
	}

	LayerNorm_Init_CUDA(&model->final_norm, config->d_model, 1e-5f);
    Linear_Init_CUDA(&model->output_layer, config->d_model, config->vocab_size);

	model->token_values = (Tensor *)calloc(1, sizeof(Tensor));
	model->position_values = (Tensor *)calloc(1, sizeof(Tensor));
	model->hidden = (Tensor *)calloc(1, sizeof(Tensor));
	model->normalized = (Tensor *)calloc(1, sizeof(Tensor));
	model->logits = (Tensor *)calloc(1, sizeof(Tensor));
    
	Model_Create_Activation_CUDA(config, config->d_model, model->token_values);
	Model_Create_Activation_CUDA(config, config->d_model, model->position_values);
	Model_Create_Activation_CUDA(config, config->d_model, model->hidden);
	Model_Create_Activation_CUDA(config, config->d_model, model->normalized);
	Model_Create_Activation_CUDA(config, config->vocab_size, model->logits);
    
	// Initialize position IDs on the host
    Token *h_position_ids = (Token *)malloc(token_count * sizeof(Token));

    for(size_t i = 0; i < token_count; i++)
        h_position_ids[i] = (Token)(i % config->context_length);

    // Allocate and copy position IDs to the device
    cudaMalloc((void **)&model->position_ids,
        token_count * sizeof(Token));

    cudaMemcpy(
        model->position_ids,
        h_position_ids,
        token_count * sizeof(Token),
        cudaMemcpyHostToDevice
    );

    free(h_position_ids);

	*output = model;

	return cudaSuccess;
}


cudaError_t Model_Free_CUDA(Model *model)
{
	for(size_t i = 0; i < model->config.num_layers; i++)
	{
		TransformerBlock_Free_CUDA(model->blocks + i);
		TransformerBlockCache_Free_CUDA(model->block_caches + i);
	}

	Embedding_Free_CUDA(&model->token_embedding);
	Embedding_Free_CUDA(&model->position_embedding);
	LayerNorm_Free_CUDA(&model->final_norm);
	Linear_Free_CUDA(&model->output_layer);

	free(model->blocks);
	free(model->block_caches);
	
	cudaFree(model->position_ids);

	Tensor_Free_CUDA(model->token_values);
	Tensor_Free_CUDA(model->position_values);
	Tensor_Free_CUDA(model->hidden);
	Tensor_Free_CUDA(model->normalized);
	Tensor_Free_CUDA(model->logits);

	free(model->token_values);
	free(model->position_values);
	free(model->hidden);
	free(model->normalized);
	free(model->logits);
	free(model);

	return cudaSuccess;
}

cudaError_t Model_Forward_CUDA(Model *model, const Token *token_ids)
{
	size_t token_count = model->config.batch_size * model->config.context_length;
    const Tensor *block_input = model->hidden;

    Embedding_Forward_CUDA(&model->token_embedding, token_ids, token_count, model->token_values);
    Embedding_Forward_CUDA(&model->position_embedding, model->position_ids, token_count, model->position_values);

	Tensor_Add_CUDA(model->token_values, model->position_values, model->hidden);

    for (size_t i = 0; i < model->config.num_layers; i++)
    {
        TransformerBlock_Forward_CUDA(&model->blocks[i], block_input, model->block_caches[i].output, &model->block_caches[i]);
        block_input = model->block_caches[i].output;
    }

    LayerNorm_Forward_CUDA(&model->final_norm, block_input, model->normalized);
    Linear_Forward_CUDA(&model->output_layer, model->normalized, model->logits);

    return cudaSuccess;
}

cudaError_t Model_Backward_CUDA(Model *model, const Token *token_ids, const Tensor *grad_logits)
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

    Tensor grad_normalized = {0}, grad_block = {0};
	
	Tensor_Init_CUDA(&grad_normalized, shape, strides);
    Tensor_Init_CUDA(&grad_block, shape, strides);
    
    const Tensor *block_input;

    size_t token_count = model->config.batch_size * model->config.context_length;

    Linear_Backward_CUDA(&model->output_layer, model->normalized, grad_logits, &grad_normalized);
    LayerNorm_Backward_CUDA(&model->final_norm, model->config.num_layers == 0 ? model->hidden : model->block_caches[model->config.num_layers - 1].output, &grad_normalized, &grad_block);

    for (size_t index = model->config.num_layers; index > 0; index--)
    {
        size_t block_index = index - 1;
        block_input = block_index == 0 ? model->hidden : model->block_caches[block_index - 1].output;
        TransformerBlock_Backward_CUDA(&model->blocks[block_index], block_input, &grad_block, &grad_normalized, &model->block_caches[block_index]);
        
		Tensor temp = grad_block;
        grad_block = grad_normalized;
		grad_normalized = temp;
    }

    Embedding_Backward_CUDA(&model->token_embedding, token_ids, token_count, &grad_block);
    Embedding_Backward_CUDA(&model->position_embedding, model->position_ids, token_count, &grad_block);

    Tensor_Free_CUDA(&grad_normalized);
    Tensor_Free_CUDA(&grad_block);

	return cudaSuccess;
}

cudaError_t Model_Zero_Gradients_CUDA(Model *model)
{
	for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
        Parameter_Zero_Gradient_CUDA(Model_Parameter_At(model, index));
	
	return cudaSuccess;
}

int Model_Save_CUDA(const Model *model, const char *filename)
{
	FILE *file = fopen(filename, "wb");
	if(file == NULL)
		return -1;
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

		float *h_values = (float *)malloc(value_count * sizeof(float));
		if(!h_values)
		{
			fclose(file);
			return -1;
		}

		cudaMemcpy(h_values, parameter->value, value_count * sizeof(float), cudaMemcpyDeviceToHost);

        if (fwrite(&parameter->rows, sizeof(parameter->rows), 1, file) != 1 || fwrite(&parameter->cols, sizeof(parameter->cols), 1, file) != 1 ||
			fwrite(h_values, sizeof(float), value_count, file) != value_count)
        {
			free(h_values);
            fclose(file);
            return -1;
        }
		
		free(h_values);
    }

    fclose(file);
    return 0;
}

int Model_Load_CUDA(Model *model, const char *filename)
{
	FILE *file = fopen(filename, "rb");
	if(file == NULL)
		return -1;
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
            cols != parameter->cols)
        {
            fclose(file);
            return -1;
        }

		size_t value_count = rows * cols;

        float *h_values = (float *)malloc(value_count * sizeof(float));

        if(h_values == NULL)
        {
            fclose(file);
            return -1;
        }

        if(fread(h_values, sizeof(float), value_count, file) != value_count)
        {
            free(h_values);
            fclose(file);
            return -1;
        }

        cudaError_t result = cudaMemcpy(parameter->value, h_values, value_count * sizeof(float), cudaMemcpyHostToDevice);

        free(h_values);
    }

    fclose(file);
    return 0;
}

cudaError_t Model_Generate_CUDA(Model *model, const Token *prompt, size_t prompt_length, Token *generated, size_t max_tokens, size_t *generated_count)
{
	if(prompt_length == 0)
		return cudaErrorInvalidValue;
	
	size_t context_length = model->config.context_length;
    size_t model_token_count = model->config.batch_size * context_length;
	size_t vocab_size = model->config.vocab_size;
    Token *context = (Token *)malloc(model_token_count * sizeof(Token));
    Token *history = (Token *)malloc((prompt_length + max_tokens) * sizeof(Token));
    size_t history_length = prompt_length;
    *generated_count = 0;

	float *h_logits = (float *)malloc(vocab_size * sizeof(float));
	Token *d_context = NULL;
	cudaMalloc((void **)&d_context, model_token_count * sizeof(Token));
    memcpy(history, prompt, prompt_length * sizeof(Token));

    while (*generated_count < max_tokens)
    {
        size_t context_used = history_length < context_length ? history_length : context_length;
        size_t history_start = history_length - context_used;
        size_t last_position = context_used - 1;

        float best_logit;
		Token next_token = 0;

        memset(context, 0, model_token_count * sizeof(Token));
        for (size_t batch = 0; batch < model->config.batch_size; batch++)
        {
            memcpy(context + batch * context_length, history + history_start, context_used * sizeof(Token));
        }

		cudaMemcpy(d_context, context, model_token_count * sizeof(Token), cudaMemcpyHostToDevice);

        Model_Forward_CUDA(model, d_context);

		cudaMemcpy(h_logits, model->logits->data + last_position * vocab_size, vocab_size * sizeof(float), cudaMemcpyDeviceToHost);

		best_logit = h_logits[0];

        for (size_t token = 1; token < vocab_size; token++)
        {
            float value = h_logits[token];

            if (value > best_logit)
            {
                best_logit = value;
                next_token = (Token)token;
            }
        }

        if (next_token == TOKENIZER_EOS_TOKEN)
            break;

        generated[(*generated_count)++] = next_token;
        history[history_length++] = next_token;
    }

	cudaFree(d_context);

    free(context);
    free(history);
	free(h_logits);

	return cudaSuccess;
}
