#include "../Shared/model.h"

int main()
{
    struct Model_Configuration debugging_config = {
        .vocab_size = 256,
        .context_length = 32,
        .d_model = 64,
        .num_layers = 2,
        .num_heads = 4,
        .d_ff = 4 * 64,
        .batch_size = 2
    };

    struct Model *model = Model_Create(&debugging_config);
}

