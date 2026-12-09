CC = gcc
MPICXX = mpicxx
NVCC = nvcc

# Override for the installed GPU/toolkit, e.g. make ARCH=sm_90.
ARCH ?= compute_90
CUDA_HOME ?= $(shell dirname "$$(dirname "$$(command -v $(NVCC))")")
CUDA_INCLUDE ?= $(CUDA_HOME)/include
CUDA_LIB ?= $(CUDA_HOME)/lib64

CFLAGS = -std=c11 -O2 -Wall -Wextra -Wpedantic
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
NVCCFLAGS = -std=c++17 -O2 -arch=$(ARCH)
INCLUDES = -I../Shared -I../Shared/Cuda
MPI_CPPFLAGS = -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
LDLIBS = -L$(CUDA_LIB) -lcudart -lm

TARGET = project4
BUILD_DIR = build
NP ?= 1
MPIRUN ?= mpirun
ARGS ?=

C_SOURCES = $(wildcard ../Shared/*.c)
CUDA_SOURCES = $(wildcard ../Shared/Cuda/*.cu)
HEADERS = $(wildcard ../Shared/*.h) $(wildcard ../Shared/Cuda/*.h)
C_OBJECTS = $(patsubst ../Shared/%.c,$(BUILD_DIR)/cpu/%.o,$(C_SOURCES))
CUDA_OBJECTS = $(patsubst ../Shared/Cuda/%.cu,$(BUILD_DIR)/cuda/%.o,$(CUDA_SOURCES))
OBJECTS = $(BUILD_DIR)/main.o $(C_OBJECTS) $(CUDA_OBJECTS)

.PHONY: all clean run
all: $(TARGET)

# main.cu has host code only; mpicxx supplies the MPI headers and libraries.
# nvcc compiles the shared CUDA kernels without relocatable device code.
$(TARGET): $(OBJECTS)
	$(MPICXX) -o $@ $^ $(LDLIBS)

$(BUILD_DIR)/main.o: main.cu $(HEADERS)
	mkdir -p $(dir $@)
	$(MPICXX) $(CXXFLAGS) $(MPI_CPPFLAGS) $(INCLUDES) -I$(CUDA_INCLUDE) -x c++ -c $< -o $@

$(BUILD_DIR)/cpu/%.o: ../Shared/%.c $(HEADERS)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/cuda/%.o: ../Shared/Cuda/%.cu $(HEADERS)
	mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

run: $(TARGET)
	$(MPIRUN) -np $(NP) ./$(TARGET) $(ARGS)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
