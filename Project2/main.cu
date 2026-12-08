#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "model_cuda.h"
#include "optimizer_cuda.h"
#include "tokenizer.h"
#include "training_cuda.h"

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
        Token generated_tokens[128];
        char generated_text[2048];

        printf("\n> ");
        fflush(stdout);

        if (fgets(prompt, sizeof(prompt), stdin) == NULL)
            break;

        prompt[strcspn(prompt, "\n")] = '\0';
        if (prompt[0] == '\0')
            break;

        prompt_length = strlen(prompt);
        token_count = Tokenizer_Encode(
            tokenizer, prompt, prompt_length, input_tokens);
        Model_Generate_CUDA(model, input_tokens, token_count,
            generated_tokens, 1024, &generated_count);
        Tokenizer_Decode(tokenizer, generated_tokens, generated_count,
            generated_text);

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

int main(int argc, char **argv)
{
    ModelConfiguration config = {0};

	config.vocab_size = 257;
    config.context_length = 128;
    config.d_model = 64;
    config.num_layers = 2;
    config.num_heads = 4;
    config.d_ff = 4 * 64;
    config.batch_size = 2;
    config.learning_rate = 3e-4f;
    config.weight_decay = 0.01f;
    config.max_steps = 3000;
    
	const char *directory = PARTIAL_PARSED_DIRECTORY;
    const char *checkpoint_filename = "project2.checkpoint";
    
	Tokenizer tokenizer;
    Dataset *dataset;
    Model *model;
    AdamW optimizer;
    
	int continue_training = 1;
    size_t steps = config.max_steps;

    if (argc > 1)
        steps = (size_t)strtoul(argv[1], NULL, 10);
    if (argc > 2)
        directory = argv[2];
    if (argc > 3)
        checkpoint_filename = argv[3];

	cudaError_t result = cudaSetDevice(0);

    if(result != cudaSuccess)
    {
        fprintf(stderr, "CUDA initialization failed: %s\n",
            cudaGetErrorString(result));
        return 1;
    }

    cudaDeviceProp prop;

    result = cudaGetDeviceProperties(&prop, 0);

    if(result != cudaSuccess)
    {
        fprintf(stderr, "Unable to query GPU: %s\n",
            cudaGetErrorString(result));
        return 1;
    }

	printf("prop.name=%s\n", prop.name);
	printf("prop.multiProcessorCount=%d\n", prop.multiProcessorCount);
	printf("prop.major=%d minor=%d\n", prop.major, prop.minor);
	printf("prop.maxThreadsPerBlock=%d\n", prop.maxThreadsPerBlock);
	printf("maxThreadsDim.x=%d maxThreadsDim.y=%d maxThreadsDim.z=%d\n", prop.maxThreadsDim[0],prop.maxThreadsDim[1],prop.maxThreadsDim[2]);
	printf("prop.maxGridSize.x=%d maxGridSize.y=%d maxGridSize.z=%d\n", prop.maxGridSize[0],prop.maxGridSize[1],prop.maxGridSize[2]);
	printf("prop.maxThreadsPerMultiProcessor=%d\n", prop.maxThreadsPerMultiProcessor);
	printf("prop.totalGlobalMem=%u\n", prop.totalGlobalMem);

    Tokenizer_Init(&tokenizer);
    Seed_Random(455);

    Model_Create_CUDA(&model, &config);

    FILE *checkpoint = fopen(checkpoint_filename, "rb");
    if (checkpoint != NULL)
    {
        fclose(checkpoint);
        if (Prompt_Yes_No("Load the existing checkpoint?"))
        {
            if (Model_Load_CUDA(model, checkpoint_filename) != 0)
            {
                fprintf(stderr, "Unable to load checkpoint: %s\n",
                    checkpoint_filename);
                Model_Free_CUDA(model);
                return 1;
            }
            printf("loaded checkpoint: %s\n", checkpoint_filename);
            continue_training =
                Prompt_Yes_No("Continue training from this checkpoint?");
        }
    }

    dataset = NULL;
    if (continue_training)
    {
        dataset = Dataset_Load(directory, &tokenizer);
        if (dataset == NULL)
        {
            fprintf(stderr, "Unable to open dataset directory: %s\n", directory);
            Model_Free_CUDA(model);
            return 1;
        }
        if (dataset->token_count < 2)
        {
            fprintf(stderr, "Dataset directory contains no usable text: %s\n", directory);
            Dataset_Free(dataset);
            Model_Free_CUDA(model);
            return 1;
        }
    }

    AdamW_Init(&optimizer, config.learning_rate, config.weight_decay);

    printf("parameters: %zu\n", Model_Parameter_Count(model));
    if (continue_training)
    {
        Training_Run_CUDA(model, dataset, &optimizer, steps);
        if (Model_Save_CUDA(model, checkpoint_filename) != 0)
        {
            fprintf(stderr, "Unable to save checkpoint: %s\n", checkpoint_filename);
            Model_Free_CUDA(model);
            Dataset_Free(dataset);
            return 1;
        }
        printf("checkpoint: %s\n", checkpoint_filename);
    }
    Prompt_Model(model, &tokenizer);

    Model_Free_CUDA(model);
    if (dataset != NULL)
        Dataset_Free(dataset);

    return 0;
}
