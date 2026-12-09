#include "dataset.h"
#include "model.h"
#include "optimizer.h"
#include "tokenizer.h"
#include "training.h"
#include "model_config.h"

#include <mpi.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void Fail(const char *message)
{
	int rank;

	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	fprintf(stderr, "rank %d: %s\n", rank, message);
	MPI_Abort(MPI_COMM_WORLD, 1);
	exit(EXIT_FAILURE);
}

static void Prompt_Model(Model *model, const Tokenizer *tokenizer)
{
	char prompt[4096];

	printf("\nTraining finished\n");

	while (1)
	{
		Token input_tokens[4096];
		Token generated_tokens[GENERATION_MAX_TOKENS];
		char generated_text[GENERATION_MAX_TOKENS * TOKENIZER_MAX_TOKEN_BYTES + 1];
		size_t generated_count;

		printf("\n> ");
		fflush(stdout);
		if (fgets(prompt, sizeof(prompt), stdin) == NULL)
			break;
		prompt[strcspn(prompt, "\n")] = '\0';
		if (prompt[0] == '\0')
			break;

		size_t token_count = Tokenizer_Encode(tokenizer, prompt, strlen(prompt), input_tokens);
		generated_count = Model_Generate(model, input_tokens, token_count, generated_tokens, GENERATION_MAX_TOKENS);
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

static void Broadcast_Model(Model *model, float *buffer, int rank)
{
	size_t offset = 0;
	size_t count = Model_Parameter_Count(model);

	if (rank == 0)
	{
		for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
		{
			Parameter *parameter = Model_Parameter_At(model, index);
			size_t value_count = parameter->rows * parameter->cols;

			memcpy(buffer + offset, parameter->value, value_count * sizeof(float));
			offset += value_count;
		}
	}

	MPI_Bcast(buffer, (int)count, MPI_FLOAT, 0, MPI_COMM_WORLD);

	if (rank != 0)
	{
		offset = 0;
		for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
		{
			Parameter *parameter = Model_Parameter_At(model, index);
			size_t value_count = parameter->rows * parameter->cols;

			memcpy(parameter->value, buffer + offset, value_count * sizeof(float));
			offset += value_count;
		}
	}
}

static void Synchronize_Gradients(Model *model, float *reduction_buffer, float local_loss, size_t accumulated_steps, int world_size, float *global_loss, double *mpi_seconds)
{
	size_t offset = 0;
	float divisor = (float)world_size * (float)accumulated_steps;

	for (size_t index = 0; index < Model_Parameter_Slots(model); index++)
	{
		Parameter *parameter = Model_Parameter_At(model, index);
		size_t value_count = parameter->rows * parameter->cols;

		memcpy(reduction_buffer + offset, parameter->gradient, value_count * sizeof(float));
		offset += value_count;
	}

	reduction_buffer[offset] = local_loss;
	double start = MPI_Wtime();
	MPI_Allreduce(MPI_IN_PLACE, reduction_buffer, (int)(offset + 1), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
	*mpi_seconds += MPI_Wtime() - start;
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

static void Training_Run_MPI(Model *model, Dataset *dataset, AdamW *optimizer, float *reduction_buffer, size_t steps, int rank, int world_size, int print_steps)
{
	const size_t accumulation_steps = GRADIENT_ACCUMULATION_STEPS / (size_t)world_size;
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

	if (!batch || !batch->inputs || !batch->targets || !grad_logits)
	    Fail("Unable to allocate training batch");

	dataset->position = ((size_t)rank * batch_tokens) % (dataset->token_count - 1);
	float accumulated_loss = 0.0f;
	size_t steps_since_sync = 0;
	size_t optimizer_steps = 0;
	double mpi_seconds = 0.0;
	double sync_seconds = 0.0;
	Model_Zero_Gradients(model);
	MPI_Barrier(MPI_COMM_WORLD);
	double start = MPI_Wtime();

	for (size_t step = 0; step < steps; step++)
	{
		Dataset_Get_Batch(dataset, batch);
		dataset->position = (dataset->position + (size_t)(world_size - 1) * batch_tokens) % (dataset->token_count - 1);

		Tensor *logits = Model_Forward(model, batch->inputs);
		float local_loss = Cross_Entropy_Forward(logits, batch->targets, batch_tokens);
		Cross_Entropy_Backward(logits, batch->targets, batch_tokens, grad_logits);
		Model_Backward(model, batch->inputs, grad_logits);
		accumulated_loss += local_loss;
		steps_since_sync++;

		if (steps_since_sync == accumulation_steps || step + 1 == steps)
		{
			float global_loss;
			size_t window_start = step + 1 - steps_since_sync;
			double sync_start = MPI_Wtime();

			Synchronize_Gradients(model, reduction_buffer, accumulated_loss, steps_since_sync, world_size, &global_loss, &mpi_seconds);
			sync_seconds += MPI_Wtime() - sync_start;
			AdamW_Step(optimizer, model, 1.0f);
			Model_Zero_Gradients(model);
			optimizer_steps++;

			if (rank == 0 && print_steps)
			{
				printf("steps %zu-%zu | loss %.6f\n", window_start + 1, step + 1, global_loss);
			}
			accumulated_loss = 0.0f;
			steps_since_sync = 0;
		}
	}

	double elapsed = MPI_Wtime() - start;
	double local_times[3] = {elapsed, mpi_seconds, sync_seconds};
	double max_times[3] = {0};
	MPI_Reduce(local_times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
	if (rank == 0)
	{
		double tokens = (double)steps * (double)world_size * (double)batch_tokens;

		printf("\noptimizer updates: %zu\n", optimizer_steps);
		printf("training time (max rank): %.6f s\n", max_times[0]);
		printf("MPI Allreduce time (max rank): %.6f s\n", max_times[1]);
		printf("gradient sync time (max rank): %.6f s\n", max_times[2]);
		if (max_times[0] > 0.0)
			printf("throughput: %.2f tokens/s\n", tokens / max_times[0]);
	}

	Tensor_Free(grad_logits);
	DatasetBatch_Free(batch);
}

int main(int argc, char **argv)
{
	if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
		return 1;

	int rank;
	int world_size;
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
		.max_steps = MODEL_MAX_STEPS
	};
	const char *directory = PARTIAL_PARSED_DIRECTORY;
	const char *checkpoint_filename = "project3.bpe.checkpoint";
	size_t steps = config.max_steps;
	int noninteractive = 0;

	if (argc > 1 && strcmp(argv[argc - 1], "--noninteractive") == 0)
	{
		noninteractive = 1;
		argc--;
	}
	if (argc > 1)
		steps = (size_t)strtoull(argv[1], NULL, 10);
	if (argc > 2)
		directory = argv[2];
	if (argc > 3)
		checkpoint_filename = argv[3];
	if (argc > 4)
		Fail("Too many arguments");
	if (steps == 0 ||
		steps % GRADIENT_ACCUMULATION_STEPS != 0 ||
		steps % (size_t)world_size != 0 ||
		GRADIENT_ACCUMULATION_STEPS % (size_t)world_size != 0)
		Fail("Invalid step or MPI rank count");

	Tokenizer tokenizer;
	Tokenizer_Init(&tokenizer);
	Seed_Random(RANDOM_SEED);

	char root_fingerprint[sizeof(BPE_FINGERPRINT)] = BPE_FINGERPRINT;
	if (MPI_Bcast(root_fingerprint, sizeof(root_fingerprint), MPI_CHAR, 0, MPI_COMM_WORLD) != MPI_SUCCESS)
		Fail("Unable to broadcast BPE vocabulary fingerprint");
	if (strcmp(root_fingerprint, BPE_FINGERPRINT) != 0)
		Fail("MPI ranks have different BPE vocabularies");

	Model *model = Model_Create(&config);
	size_t count = Model_Parameter_Count(model);
	float *reduction_buffer = malloc((count + 1) * sizeof(float));
	if (!reduction_buffer)
		Fail("Unable to allocate MPI reduction buffer");

	int continue_training = 1;
	if (rank == 0)
	{
		FILE *checkpoint = fopen(checkpoint_filename, "rb");
		int exists = checkpoint != NULL;

		if (checkpoint)
			fclose(checkpoint);
		if (exists && !noninteractive &&
			Prompt_Yes_No("Load the existing checkpoint?"))
		{
			if (Model_Load(model, checkpoint_filename) != 0)
				Fail("Unable to load checkpoint");
			printf("loaded checkpoint: %s\n", checkpoint_filename);
			if (!noninteractive)
			{
				continue_training = Prompt_Yes_No("Continue training from this checkpoint?");
			}
		}
	}

	MPI_Bcast(&continue_training, 1, MPI_INT, 0, MPI_COMM_WORLD);
	size_t local_steps = steps / (size_t)world_size;
	Broadcast_Model(model, reduction_buffer, rank);

	Dataset *dataset = NULL;
	if (continue_training)
	{
		DIR *dir = opendir(directory);
		if (!dir)
			Fail("Unable to open dataset directory");
		closedir(dir);
		dataset = Dataset_Load(directory, &tokenizer);
		if (!dataset || dataset->token_count < 2)
			Fail("Dataset contains fewer than two tokens");
	}

	AdamW optimizer;
	AdamW_Init(&optimizer, config.learning_rate, config.weight_decay);
	if (rank == 0)
	{
		printf("parameters: %zu\n", count);
		printf("steps: %zu | local steps: %zu | MPI ranks: %d | accumulation: %zu\n",
			steps, local_steps, world_size,
			(size_t)GRADIENT_ACCUMULATION_STEPS);
	}

	if (continue_training)
	{
		Training_Run_MPI(model, dataset, &optimizer, reduction_buffer, local_steps, rank, world_size, !noninteractive);
		if (rank == 0)
		{
			if (Model_Save(model, checkpoint_filename) != 0)
				Fail("Unable to save checkpoint");
			printf("checkpoint: %s\n", checkpoint_filename);
		}
	}

	MPI_Barrier(MPI_COMM_WORLD);
	if (rank == 0 && !noninteractive)
		Prompt_Model(model, &tokenizer);

	free(reduction_buffer);
	Model_Free(model);
	if (dataset)
		Dataset_Free(dataset);
	MPI_Finalize();
	return 0;
}
