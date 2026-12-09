CC = mpicc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Wpedantic
INCLUDES = -I../Shared
LDLIBS = -lm

TARGET = project3
BUILD_DIR = build
NP ?= 1
MPIRUN ?= mpirun
ARGS ?=

SOURCES = main.c $(wildcard ../Shared/*.c)
HEADERS = $(wildcard ../Shared/*.h)
C_OBJECTS = $(patsubst ../Shared/%.c,$(BUILD_DIR)/shared/%.o,$(filter ../Shared/%.c,$(SOURCES)))
OBJECTS = $(BUILD_DIR)/main.o $(C_OBJECTS)

.PHONY: all clean run
all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD_DIR)/main.o: main.c $(HEADERS)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/shared/%.o: ../Shared/%.c $(HEADERS)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

run: $(TARGET)
	$(MPIRUN) -np $(NP) ./$(TARGET) $(ARGS)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)
