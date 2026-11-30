#pragma once

#include <stdint.h>
#include <stddef.h>

struct Model_Configuration
{
    size_t vocab_size;
    size_t context_length;
    size_t d_model;
    size_t num_layers;
    size_t num_heads;
    size_t d_ff;
    size_t batch_size;
    size_t learning_rate;
    size_t weight_decay;
    size_t max_steps;
} Model_Configuration;

struct Model
{
    struct Model_Configuration *config;
} Model;

struct Model *Model_Create(struct Model_Configuration *config);





