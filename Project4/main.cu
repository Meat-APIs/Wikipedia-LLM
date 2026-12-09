#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include <dirent.h>
#include <errno.h>

#include "dataset.h"
#include "model_cuda.h"
#include "optimizer_cuda.h"
#include "tokenizer.h"
#include "tensor_cuda.h"
#include "neural_cuda.h"
#include "model_config.h"

static void Fail(const char *message)
{
	int rank;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	fprintf(stderr, "rank %d: %s\n", rank, message);
	MPI_Abort(MPI_COMM_WORLD, 1);
	exit(EXIT_FAILURE);
}

static void Check_CUDA(cudaError_t result, const char *operation)
{
	if(result != cudaSuccess)
	{
		fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
		Fail("CUDA operation failed");
	}
}

#define CUDA_CHECK(call) Check_CUDA((call), #call)

static void Check_MPI(int result, const char *operation)
{
	if(result != MPI_SUCCESS)
	{
		char message[MPI_MAX_ERROR_STRING];
		int length;
		MPI_Error_string(result, message, &length);
		fprintf(stderr, "%s: %.*s\n", operation, length, message);
		Fail("MPI operation failed");
	}
}

#define MPI_CHECK(call) Check_MPI((call), #call)

static int To_MPI_Count(size_t count)
{
	if(count > INT_MAX)
		Fail("MPI buffer exceeds the int count limit");
	return (int)count;
}

static void Prompt_Model(Model *model, const Tokenizer *tokenizer)
{
	char prompt[4096];
	printf("\nTraining finished\n");

	while(1)
	{
		Token input_tokens[4096];
		Token generated_tokens[GENERATION_MAX_TOKENS];
		char generated_text[GENERATION_MAX_TOKENS * TOKENIZER_MAX_TOKEN_BYTES + 1];
		size_t generated_count = 0;

		printf("\n> ");
		fflush(stdout);
		if(fgets(prompt, sizeof(prompt), stdin) == NULL)
			break;
		prompt[strcspn(prompt, "\n")] = '\0';
		if(prompt[0] == '\0')
			break;

		size_t token_count = Tokenizer_Encode(tokenizer, prompt,
			strlen(prompt), input_tokens);
		CUDA_CHECK(Model_Generate_CUDA(model, input_tokens, token_count,
			generated_tokens, GENERATION_MAX_TOKENS, &generated_count));
		Tokenizer_Decode(tokenizer, generated_tokens, generated_count, generated_text);
		printf("%s%s\n", prompt, generated_text);
	}
}

static int Prompt_Yes_No(const char *prompt)
{
	char answer[16];
	while(1)
	{
		printf("%s [y/n]: ", prompt);
		fflush(stdout);
		if(fgets(answer, sizeof(answer), stdin) == NULL)
			return 0;
		if(answer[0] == 'y' || answer[0] == 'Y')
			return 1;
		if(answer[0] == 'n' || answer[0] == 'N')
			return 0;
		printf("Please enter y or n.\n");
	}
}

// Use the rank within the node, not the global rank, to select a GPU.
static void Assign_GPU(int rank, int allow_shared_gpu)
{
	MPI_Comm local_comm;
	int local_rank, local_size, device_count, device;
	MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
		rank, MPI_INFO_NULL, &local_comm));
	MPI_CHECK(MPI_Comm_rank(local_comm, &local_rank));
	MPI_CHECK(MPI_Comm_size(local_comm, &local_size));
	CUDA_CHECK(cudaGetDeviceCount(&device_count));
	if(device_count == 0)
		Fail("No visible CUDA devices");

	// A scheduler may mask the devices so each rank sees just its assigned GPU.
	// PROJECT4_GPU_MASKED=1 explicitly selects that mode.
	const char *masked = getenv("PROJECT4_GPU_MASKED");
	if(masked != NULL && strcmp(masked, "1") == 0)
	{
		if(device_count != 1)
			Fail("PROJECT4_GPU_MASKED=1 requires exactly one visible GPU per rank");
		device = 0;
	}
	else if(allow_shared_gpu)
		device = local_rank % device_count;
	else
	{
		if(local_size > device_count)
			Fail("More local ranks than visible GPUs; use scheduler GPU masking or --share-gpu for testing");
		device = local_rank;
	}

	CUDA_CHECK(cudaSetDevice(device));
	cudaDeviceProp prop;
	CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
	char hostname[MPI_MAX_PROCESSOR_NAME];
	int name_length;
	MPI_CHECK(MPI_Get_processor_name(hostname, &name_length));
	printf("rank %d on %s | local rank %d | CUDA device %d: %s\n",
		rank, hostname, local_rank, device, prop.name);
	fflush(stdout);
	MPI_CHECK(MPI_Comm_free(&local_comm));
}

// One host buffer holds all parameter values during initialization.
static void Broadcast_Model(Model *model, float *buffer, int rank)
{
	size_t offset = 0;
	size_t count = Model_Parameter_Count(model);
	if(rank == 0)
	{
		for(size_t index = 0; index < Model_Parameter_Slots(model); index++)
		{
			Parameter *parameter = Model_Parameter_At(model, index);
			size_t value_count = parameter->rows * parameter->cols;
			CUDA_CHECK(cudaMemcpy(buffer + offset, parameter->value,
				value_count * sizeof(float), cudaMemcpyDeviceToHost));
			offset += value_count;
		}
	}
	MPI_CHECK(MPI_Bcast(buffer, To_MPI_Count(count), MPI_FLOAT, 0, MPI_COMM_WORLD));
	if(rank != 0)
	{
		offset = 0;
		for(size_t index = 0; index < Model_Parameter_Slots(model); index++)
		{
			Parameter *parameter = Model_Parameter_At(model, index);
			size_t value_count = parameter->rows * parameter->cols;
			CUDA_CHECK(cudaMemcpy(parameter->value, buffer + offset,
				value_count * sizeof(float), cudaMemcpyHostToDevice));
			offset += value_count;
		}
	}
	CUDA_CHECK(cudaDeviceSynchronize());
}

// Same packed reduction as Project 3, but GPU gradients must be staged on the host.
static void Synchronize_Gradients(Model *model, float *reduction_buffer,
	float local_loss, size_t accumulated_steps, int world_size, float *global_loss,
	double *mpi_seconds)
{
	size_t offset = 0;
	float divisor = (float)world_size * (float)accumulated_steps;
	CUDA_CHECK(cudaDeviceSynchronize());

	for(size_t index = 0; index < Model_Parameter_Slots(model); index++)
	{
		Parameter *parameter = Model_Parameter_At(model, index);
		size_t value_count = parameter->rows * parameter->cols;
		CUDA_CHECK(cudaMemcpy(reduction_buffer + offset, parameter->gradient,
			value_count * sizeof(float), cudaMemcpyDeviceToHost));
		offset += value_count;
	}

	reduction_buffer[offset] = local_loss;
	double start = MPI_Wtime();
	MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, reduction_buffer,
		To_MPI_Count(offset + 1), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD));
	*mpi_seconds += MPI_Wtime() - start;

	*global_loss = reduction_buffer[offset] / divisor;
	for(size_t i = 0; i < offset; i++)
		reduction_buffer[i] /= divisor;

	offset = 0;
	for(size_t index = 0; index < Model_Parameter_Slots(model); index++)
	{
		Parameter *parameter = Model_Parameter_At(model, index);
		size_t value_count = parameter->rows * parameter->cols;
		CUDA_CHECK(cudaMemcpy(parameter->gradient, reduction_buffer + offset,
			value_count * sizeof(float), cudaMemcpyHostToDevice));
		offset += value_count;
	}
}

// Optional per-rank text shard. Uses the same tokenizer/EOS rules as Dataset_Load.
static Dataset *Load_Shard(const char *directory, const Tokenizer *tokenizer, int rank)
{
	char path[4096];
	int length = snprintf(path, sizeof(path), "%s/shard_%d.txt", directory, rank);
	if(length < 0 || (size_t)length >= sizeof(path))
		Fail("Shard path is too long");
	FILE *file = fopen(path, "rb");
	if(file == NULL)
	{
		fprintf(stderr, "Unable to open shard: %s\n", path);
		Fail("Unable to load local dataset");
	}
	if(fseek(file, 0, SEEK_END) != 0)
		Fail("Unable to seek shard");
	long length_bytes = ftell(file);
	if(length_bytes <= 0 || (uintmax_t)length_bytes >= SIZE_MAX / sizeof(Token))
		Fail("Invalid or oversized shard");
	rewind(file);
	size_t bytes = (size_t)length_bytes;
	char *text = (char *)malloc(bytes);
	Dataset *dataset = (Dataset *)calloc(1, sizeof(Dataset));
	if(!text || !dataset)
		Fail("Unable to allocate shard");
	dataset->tokens = (Token *)malloc((bytes + 1) * sizeof(Token));
	if(!dataset->tokens)
		Fail("Unable to allocate shard tokens");
	if(fread(text, 1, bytes, file) != bytes)
		Fail("Unable to read shard");
	fclose(file);
	dataset->token_count = Tokenizer_Encode(tokenizer, text, bytes, dataset->tokens);
	free(text);
	if(dataset->token_count > 0 && dataset->tokens[dataset->token_count - 1] != tokenizer->eos_token)
		dataset->tokens[dataset->token_count++] = tokenizer->eos_token;
	for(size_t i = 0; i < dataset->token_count; i++)
		if(dataset->tokens[i] == tokenizer->eos_token)
			dataset->document_count++;
	printf("rank %d loaded %s (%zu tokens)\n", rank, path, dataset->token_count);
	return dataset;
}

// The replicated-data offset scheme requires the exact same token stream on all ranks.
static void Verify_Replicated_Dataset(const Dataset *dataset)
{
	unsigned long long signature[2] = {(unsigned long long)dataset->token_count,
		14695981039346656037ULL};
	for(size_t i = 0; i < dataset->token_count; i++)
	{
		signature[1] ^= (unsigned long long)dataset->tokens[i];
		signature[1] *= 1099511628211ULL;
	}
	unsigned long long minimum[2], maximum[2];
	MPI_CHECK(MPI_Allreduce(signature, minimum, 2, MPI_UNSIGNED_LONG_LONG,
		MPI_MIN, MPI_COMM_WORLD));
	MPI_CHECK(MPI_Allreduce(signature, maximum, 2, MPI_UNSIGNED_LONG_LONG,
		MPI_MAX, MPI_COMM_WORLD));
	if(minimum[0] != maximum[0] || minimum[1] != maximum[1])
		Fail("Replicated datasets differ (possibly readdir order); use identical ordered data or --sharded");
}

static void Training_Run_MPI_CUDA(Model *model, Dataset *dataset, AdamW *optimizer,
	float *reduction_buffer, size_t steps, int rank, int world_size, int sharded, int print_steps)
{
	const size_t accumulation_steps = GRADIENT_ACCUMULATION_STEPS / (size_t)world_size;
	size_t grad_shape[4] = {model->config.batch_size,
		model->config.context_length, model->config.vocab_size, 0};
	size_t grad_strides[4] = {model->config.context_length * model->config.vocab_size,
		model->config.vocab_size, 1, 0};
	size_t batch_tokens = model->config.batch_size * model->config.context_length;
	size_t bytes = batch_tokens * sizeof(Token);
	DatasetBatch *batch = DatasetBatch_Create(model->config.batch_size,
		model->config.context_length);
	if(!batch || !batch->inputs || !batch->targets)
		Fail("Unable to allocate training batch");

	Tensor grad_logits = {};
	Token *d_inputs = NULL, *d_targets = NULL;
	float *d_loss = NULL;
	CUDA_CHECK(Tensor_Init_CUDA(&grad_logits, grad_shape, grad_strides));
	CUDA_CHECK(cudaMalloc((void **)&d_inputs, bytes));
	CUDA_CHECK(cudaMalloc((void **)&d_targets, bytes));
	CUDA_CHECK(cudaMalloc((void **)&d_loss, sizeof(float)));

	dataset->position = sharded ? 0 : ((size_t)rank * batch_tokens) % (dataset->token_count - 1);
	float accumulated_loss = 0.0f;
	size_t steps_since_sync = 0, optimizer_steps = 0;
	double mpi_seconds = 0.0, sync_seconds = 0.0;
	CUDA_CHECK(Model_Zero_Gradients_CUDA(model));
	CUDA_CHECK(cudaDeviceSynchronize());
	MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
	double start = MPI_Wtime();

	for(size_t step = 0; step < steps; step++)
	{
		float local_loss;
		Dataset_Get_Batch(dataset, batch);
		if(!sharded)
			dataset->position = (dataset->position + (size_t)(world_size - 1) * batch_tokens)
				% (dataset->token_count - 1);

		CUDA_CHECK(cudaMemcpy(d_inputs, batch->inputs, bytes, cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy(d_targets, batch->targets, bytes, cudaMemcpyHostToDevice));
		CUDA_CHECK(Model_Forward_CUDA(model, d_inputs));
		CUDA_CHECK(Cross_Entropy_Forward_CUDA(model->logits, d_targets, batch_tokens, d_loss));
		CUDA_CHECK(Cross_Entropy_Backward_CUDA(model->logits, d_targets, batch_tokens, &grad_logits));
		// Do NOT zero parameter gradients or run AdamW on each microbatch.
		CUDA_CHECK(Model_Backward_CUDA(model, d_inputs, &grad_logits));
		CUDA_CHECK(cudaMemcpy(&local_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
		accumulated_loss += local_loss;
		steps_since_sync++;

		if(steps_since_sync == accumulation_steps || step + 1 == steps)
		{
			float global_loss;
			size_t window_start = step + 1 - steps_since_sync;
			double sync_start = MPI_Wtime();
			Synchronize_Gradients(model, reduction_buffer, accumulated_loss,
				steps_since_sync, world_size, &global_loss, &mpi_seconds);
			sync_seconds += MPI_Wtime() - sync_start;
			AdamW_Step_CUDA(optimizer, model, 1.0f);
			CUDA_CHECK(cudaGetLastError());
			CUDA_CHECK(Model_Zero_Gradients_CUDA(model));
			optimizer_steps++;
			if(rank == 0 && print_steps)
				printf("steps %zu-%zu | loss %.6f\n", window_start + 1, step + 1, global_loss);
			accumulated_loss = 0.0f;
			steps_since_sync = 0;
		}
	}

	CUDA_CHECK(cudaDeviceSynchronize());
	double elapsed = MPI_Wtime() - start;
	double local_times[3] = {elapsed, mpi_seconds, sync_seconds};
	double max_times[3] = {0};
	MPI_CHECK(MPI_Reduce(local_times, max_times, 3, MPI_DOUBLE,
		MPI_MAX, 0, MPI_COMM_WORLD));
	if(rank == 0)
	{
		double tokens = (double)steps * (double)world_size * (double)batch_tokens;
		printf("\noptimizer updates: %zu\n", optimizer_steps);
		printf("training time (max rank): %.6f s\n", max_times[0]);
		printf("MPI Allreduce time (max rank): %.6f s\n", max_times[1]);
		printf("gradient sync incl. staging (max rank): %.6f s\n", max_times[2]);
		if(max_times[0] > 0.0)
			printf("throughput: %.2f tokens/s\n", tokens / max_times[0]);
	}

	CUDA_CHECK(cudaFree(d_inputs));
	CUDA_CHECK(cudaFree(d_targets));
	CUDA_CHECK(cudaFree(d_loss));
	CUDA_CHECK(Tensor_Free_CUDA(&grad_logits));
	DatasetBatch_Free(batch);
}

int main(int argc, char **argv)
{
	if(MPI_Init(&argc, &argv) != MPI_SUCCESS)
		return 1;
	int rank, world_size;
	MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
	MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
	MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

	ModelConfiguration config = {};
	config.vocab_size = MODEL_VOCAB_SIZE;
	config.context_length = MODEL_CONTEXT_LENGTH;
	config.d_model = MODEL_D_MODEL;
	config.num_layers = MODEL_NUM_LAYERS;
	config.num_heads = MODEL_NUM_HEADS;
	config.d_ff = MODEL_D_FF;
	config.batch_size = MODEL_BATCH_SIZE;
	config.learning_rate = MODEL_LEARNING_RATE;
	config.weight_decay = MODEL_WEIGHT_DECAY;
	config.max_steps = MODEL_MAX_STEPS;

	const char *directory = PARTIAL_PARSED_DIRECTORY;
	const char *checkpoint_filename = "project4.bpe.checkpoint";
	size_t steps = config.max_steps;
	int sharded = 0, share_gpu = 1, positional = 0;
	int noninteractive = 0, resume = 0;
	for(int i = 1; i < argc; i++)
	{
		if(strcmp(argv[i], "--sharded") == 0) sharded = 1;
		else if(strcmp(argv[i], "--share-gpu") == 0) share_gpu = 1;
		else if(strcmp(argv[i], "--exclusive-gpu") == 0) share_gpu = 0;
		else if(strcmp(argv[i], "--noninteractive") == 0) noninteractive = 1;
		else if(strcmp(argv[i], "--resume") == 0) resume = 1;
		else if(strcmp(argv[i], "--help") == 0)
		{
			if(rank == 0)
				printf("Usage: project4 [steps] [dataset_dir] [checkpoint] [--sharded] [--share-gpu] [--exclusive-gpu] [--noninteractive] [--resume]\n");
			MPI_Finalize();
			return 0;
		}
		else if(argv[i][0] == '-') Fail("Unknown option");
		else if(positional == 0)
		{
			char *end;
			errno = 0;
			unsigned long long value = strtoull(argv[i], &end, 10);
			if(errno || end == argv[i] || *end != '\0' || value > SIZE_MAX)
				Fail("Invalid step count");
			steps = (size_t)value;
			positional++;
		}
		else if(positional == 1) { directory = argv[i]; positional++; }
		else if(positional == 2) { checkpoint_filename = argv[i]; positional++; }
		else Fail("Too many positional arguments");
	}

	if(config.num_heads == 0 || config.d_model % config.num_heads != 0 ||
		config.batch_size == 0 || config.context_length == 0 ||
		GRADIENT_ACCUMULATION_STEPS == 0 ||
		GRADIENT_ACCUMULATION_STEPS % (size_t)world_size != 0)
		Fail("Invalid model configuration");

	char root_fingerprint[sizeof(BPE_FINGERPRINT)] = BPE_FINGERPRINT;
	MPI_CHECK(MPI_Bcast(root_fingerprint, sizeof(root_fingerprint), MPI_CHAR, 0, MPI_COMM_WORLD));
	if(strcmp(root_fingerprint, BPE_FINGERPRINT) != 0)
		Fail("MPI ranks have different BPE vocabularies");
	Assign_GPU(rank, share_gpu);
	Tokenizer tokenizer;
	Tokenizer_Init(&tokenizer);
	if(config.vocab_size != tokenizer.vocab_size)
		Fail("Model vocabulary does not match tokenizer");
	Seed_Random(RANDOM_SEED);
	Model *model = NULL;
	CUDA_CHECK(Model_Create_CUDA(&model, &config));
	if(!model) Fail("Unable to create model");
	CUDA_CHECK(cudaDeviceSynchronize());

	// Guard against missing parameter allocations in the existing CUDA backend.
	for(size_t index = 0; index < Model_Parameter_Slots(model); index++)
	{
		Parameter *p = Model_Parameter_At(model, index);
		if(!p || !p->value || !p->gradient || !p->first_moment || !p->second_moment)
			Fail("Model parameter allocation failed");
	}
	size_t count = Model_Parameter_Count(model);
	if(count >= INT_MAX) Fail("Model too large for a single packed MPI reduction");
	float *reduction_buffer = NULL;
	CUDA_CHECK(cudaMallocHost((void **)&reduction_buffer, (count + 1) * sizeof(float)));

	int continue_training = 1;
	if(rank == 0)
	{
		FILE *checkpoint = fopen(checkpoint_filename, "rb");
		int exists = checkpoint != NULL;
		if(checkpoint) fclose(checkpoint);
		if(resume && !exists) Fail("Requested checkpoint does not exist");
		if(resume || (exists && !noninteractive && Prompt_Yes_No("Load the existing checkpoint?")))
		{
			if(Model_Load_CUDA(model, checkpoint_filename) != 0)
				Fail("Unable to load checkpoint");
			printf("loaded checkpoint: %s\n", checkpoint_filename);
			if(!noninteractive) continue_training = Prompt_Yes_No("Continue training from this checkpoint?");
		}
	}
	MPI_CHECK(MPI_Bcast(&continue_training, 1, MPI_INT, 0, MPI_COMM_WORLD));
	if(continue_training && steps == 0) Fail("Training needs at least one step");
	if(continue_training && steps % (size_t)world_size != 0)
		Fail("Step count must be divisible by the MPI rank count");
	if(continue_training && steps % GRADIENT_ACCUMULATION_STEPS != 0)
		Fail("Step count must be divisible by the accumulation count");
	size_t local_steps = steps / (size_t)world_size;
	Broadcast_Model(model, reduction_buffer, rank);

	Dataset *dataset = NULL;
	if(continue_training)
	{
		if(sharded) dataset = Load_Shard(directory, &tokenizer, rank);
		else
		{
			// Verify the dataset directory before loading.
			DIR *dir = opendir(directory);
			if(!dir) Fail("Unable to open dataset directory");
			closedir(dir);
			dataset = Dataset_Load(directory, &tokenizer);
		}
		if(!dataset || dataset->token_count < 2) Fail("Dataset contains fewer than two tokens");
		if(!sharded) Verify_Replicated_Dataset(dataset);
	}

	AdamW optimizer;
	AdamW_Init(&optimizer, config.learning_rate, config.weight_decay);
	if(rank == 0)
	{
		printf("parameters: %zu\n", count);
		printf("steps: %zu | local steps: %zu | MPI ranks: %d | accumulation: %zu\n", steps, local_steps, world_size, (size_t)GRADIENT_ACCUMULATION_STEPS);
	}
	if(continue_training)
	{
		Training_Run_MPI_CUDA(model, dataset, &optimizer, reduction_buffer, local_steps, rank, world_size, sharded, !noninteractive);
		if(rank == 0)
		{
			if(Model_Save_CUDA(model, checkpoint_filename) != 0)
				Fail("Unable to save checkpoint");

			printf("checkpoint: %s\n", checkpoint_filename);
		}
	}
	MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
	if(rank == 0 && !noninteractive) Prompt_Model(model, &tokenizer);

	CUDA_CHECK(cudaFreeHost(reduction_buffer));
	CUDA_CHECK(Model_Free_CUDA(model));
	if(dataset) Dataset_Free(dataset);
	MPI_CHECK(MPI_Finalize());
	return 0;
}
