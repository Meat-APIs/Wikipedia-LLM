CC = gcc
NVCC = nvcc

ARCH ?= compute_90

CFLAGS = -std=c11 -O2 -Wall -Wextra -Wpedantic
NVCCFLAGS = -std=c++17 -O2 -arch=$(ARCH)

INCLUDES = -I../Shared -I../Shared/Cuda
LDLIBS = -lm

TARGET = project2

BUILD_DIR = build

C_SOURCES = $(wildcard ../Shared/*.c)
CUDA_SOURCES = $(wildcard ../Shared/Cuda/*.cu)

HEADERS = $(wildcard ../Shared/*.h) \
          $(wildcard ../Shared/Cuda/*.h)

C_OBJECTS = $(patsubst ../Shared/%.c,$(BUILD_DIR)/cpu/%.o,$(C_SOURCES))
CUDA_OBJECTS = $(patsubst ../Shared/Cuda/%.cu,$(BUILD_DIR)/cuda/%.o,$(CUDA_SOURCES))

OBJECTS = $(BUILD_DIR)/main.o $(C_OBJECTS) $(CUDA_OBJECTS)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD_DIR)/main.o: main.cu $(HEADERS)
	mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/cpu/%.o: ../Shared/%.c $(HEADERS)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/cuda/%.o: ../Shared/Cuda/%.cu $(HEADERS)
	mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
