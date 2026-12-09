#include "../Shared/dataset.h"
#include "../Shared/model.h"
#include "../Shared/optimizer.h"
#include "../Shared/tokenizer.h"
#include "../Shared/training.h"
#include "../Shared/model_config.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void Prompt_Model(Model *model, const Tokenizer *tokenizer)
{
    char prompt[4096];

    printf("\nTraining finished\n");

    while (1)
    {
        size_t prompt_length;
        size_t token_count;
        size_t generated_count;
        Token input_tokens[4096];
        Token generated_tokens[GENERATION_MAX_TOKENS];
        char generated_text[2048];

        printf("\n> ");
        fflush(stdout);

        if (fgets(prompt, sizeof(prompt), stdin) == NULL)
            break;

        prompt[strcspn(prompt, "\n")] = '\0';
        if (prompt[0] == '\0')
            break;

        prompt_length = strlen(prompt);
        token_count = Tokenizer_Encode(tokenizer, prompt, prompt_length, input_tokens);
        generated_count = Model_Generate(model, input_tokens, token_count, generated_tokens, sizeof(generated_tokens) / sizeof(generated_tokens[0]));
        Tokenizer_Decode(tokenizer, generated_tokens, generated_count, generated_text);

        printf("%s%s\n", prompt, generated_text);
    }
}

static int Prompt_Yes_No(const char *prompt)
{
    char answer[16];

    while (1)
    {
        printf("%s [y/n]: ", prompt);
        fflush(stdout);

        if (fgets(answer, sizeof(answer), stdin) == NULL)
            return 0;
        if (answer[0] == 'y' || answer[0] == 'Y')
            return 1;
        if (answer[0] == 'n' || answer[0] == 'N')
            return 0;

        printf("Please enter y or n.\n");
    }
}

static void Broadcast_Model(Model *model)
{
    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        int value_count = (int)(parameter->rows * parameter->cols);

        MPI_Bcast(parameter->value, value_count, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }
}

static void Synchronize_Gradients(Model *model, float *reduction_buffer, float local_loss, size_t accumulated_steps, int world_size, float *global_loss)
{
    size_t offset = 0;
    float divisor = (float)(world_size * accumulated_steps);

    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        size_t value_count = parameter->rows * parameter->cols;

        memcpy(reduction_buffer + offset, parameter->gradient, value_count * sizeof(float));
        offset += value_count;
    }

    reduction_buffer[offset] = local_loss;
    MPI_Allreduce(MPI_IN_PLACE, reduction_buffer, (int)(offset + 1), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    *global_loss = reduction_buffer[offset] / divisor;

    offset = 0;
    for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
    {
        Parameter *parameter = Model_Parameter_At(model, index);
        size_t value_count = parameter->rows * parameter->cols;

        for (size_t value_index = 0; value_index < value_count; value_index++)
            parameter->gradient[value_index] = reduction_buffer[offset + value_index] / divisor;
        offset += value_count;
    }
}

static void Training_Run_MPI(Model *model, Dataset *dataset, AdamW *optimizer, size_t steps, int rank, int world_size)
{
    const size_t accumulation_steps = GRADIENT_ACCUMULATION_STEPS;
    size_t grad_shape[4] = {
        model->config.batch_size,
        model->config.context_length,
        model->config.vocab_size,
        0
    };

    size_t grad_strides[4] = {
        model->config.context_length * model->config.vocab_size,
        model->config.vocab_size,
        1,
        0
    };

    size_t batch_tokens = model->config.batch_size * model->config.context_length;
    DatasetBatch *batch = DatasetBatch_Create(model->config.batch_size, model->config.context_length);
    Tensor *grad_logits = Tensor_Create(grad_shape, grad_strides);
    float *reduction_buffer = malloc((Model_Parameter_Count(model) + 1) * sizeof(float));
    float accumulated_loss = 0.0f;
    size_t steps_since_sync = 0;

    dataset->position = ((size_t)rank * batch_tokens) % (dataset->token_count - 1);
    Model_Zero_Gradients(model);

    for (size_t step = 0; step < steps; step++)
    {
        float local_loss;
        size_t target_count = batch->batch_size * batch->context_length;
        Tensor *logits;

        Dataset_Get_Batch(dataset, batch);
        dataset->position = (dataset->position + (size_t)(world_size - 1) * batch_tokens) % (dataset->token_count - 1);

        logits = Model_Forward(model, batch->inputs);
        local_loss = Cross_Entropy_Forward(logits, batch->targets, target_count);

        Cross_Entropy_Backward(logits, batch->targets, target_count, grad_logits);
        Model_Backward(model, batch->inputs, grad_logits);

        accumulated_loss += local_loss;
        steps_since_sync++;

        if (steps_since_sync == accumulation_steps || step + 1 == steps)
        {
            float global_loss;
            size_t window_start = step + 1 - steps_since_sync;

            Synchronize_Gradients(model, reduction_buffer, accumulated_loss, steps_since_sync, world_size, &global_loss);
            AdamW_Step(optimizer, model);

            if (rank == 0)
                printf("steps %zu-%zu | loss %.6f\n", window_start + 1, step + 1, global_loss);

            Model_Zero_Gradients(model);
            accumulated_loss = 0.0f;
            steps_since_sync = 0;
        }
    }

    free(reduction_buffer);
    Tensor_Free(grad_logits);
    DatasetBatch_Free(batch);
}

int main(int argc, char **argv)
{
    const char *directory = PARTIAL_PARSED_DIRECTORY;
    Tokenizer tokenizer;
    Dataset *dataset;
    Model *model;
    AdamW optimizer;
    const char *checkpoint_filename = "project3.checkpoint";
    int continue_training = 1;
    int rank;
    int world_size;
    int success;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

	ModelConfiguration config = {
		.vocab_size = MODEL_VOCAB_SIZE,
		.context_length = MODEL_CONTEXT_LENGTH,
		.d_model = MODEL_D_MODEL,
		.num_layers = MODEL_NUM_LAYERS,
		.num_heads = MODEL_NUM_HEADS,
		.d_ff = MODEL_D_FF,
		.batch_size = MODEL_BATCH_SIZE,
		.learning_rate = MODEL_LEARNING_RATE,
		.weight_decay = MODEL_WEIGHT_DECAY,
		.max_steps = MODEL_MAX_STEPS / world_size
	};

    size_t steps = config.max_steps;
    if (rank == 0)
    {
        printf("Running %zu times to make an effective %zu steps\n", steps, steps * world_size);
        fflush(stdout);
    }

    if (argc > 1)
        steps = (size_t)strtoul(argv[1], NULL, 10);
    if (argc > 2)
        directory = argv[2];
    if (argc > 3)
        checkpoint_filename = argv[3];

    Tokenizer_Init(&tokenizer);
    Seed_Random(RANDOM_SEED);

    model = Model_Create(&config);
    success = 1;

    if (rank == 0)
    {
        FILE *checkpoint = fopen(checkpoint_filename, "rb");

        if (checkpoint != NULL)
        {
            fclose(checkpoint);
            if (Prompt_Yes_No("Load the existing checkpoint?"))
            {
                if (Model_Load(model, checkpoint_filename) != 0)
                {
                    fprintf(stderr, "Unable to load checkpoint: %s\n", checkpoint_filename);
                    success = 0;
                }
                else
                {
                    printf("loaded checkpoint: %s\n", checkpoint_filename);
                    continue_training = Prompt_Yes_No("Continue training from this checkpoint?");
                }
            }
        }
    }

    MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!success)
    {
        Model_Free(model);
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&continue_training, 1, MPI_INT, 0, MPI_COMM_WORLD);
    Broadcast_Model(model);

    dataset = NULL;
    if (continue_training)
    {
        dataset = Dataset_Load(directory, &tokenizer);
        if (dataset == NULL || dataset->token_count < 2)
        {
            if (rank == 0)
                fprintf(stderr, "Dataset directory contains no usable text: %s\n",
                    directory);
            Model_Free(model);
            MPI_Finalize();
            return 1;
        }
    }

    AdamW_Init(&optimizer, config.learning_rate, config.weight_decay);

    if (rank == 0)
        printf("parameters: %zu\n", Model_Parameter_Count(model));
    if (continue_training)
    {
        Training_Run_MPI(model, dataset, &optimizer, steps, rank, world_size);

        success = 1;
        if (rank == 0 && Model_Save(model, checkpoint_filename) != 0)
        {
            fprintf(stderr, "Unable to save checkpoint: %s\n", checkpoint_filename);
            success = 0;
        }
        MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!success)
        {
            Model_Free(model);
            Dataset_Free(dataset);
            MPI_Finalize();
            return 1;
        }
        if (rank == 0)
            printf("checkpoint: %s\n", checkpoint_filename);
    }

    if (rank == 0)
        Prompt_Model(model, &tokenizer);

    Model_Free(model);
    if (dataset != NULL)
        Dataset_Free(dataset);

    MPI_Finalize();
    return 0;
}
