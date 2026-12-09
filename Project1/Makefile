CC = cc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Wpedantic
LDLIBS = -lm

TARGET = project1
SOURCES = main.c $(wildcard ../Shared/*.c)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(wildcard ../Shared/*.h)
	$(CC) $(CFLAGS) -o $@ $(SOURCES) $(LDLIBS)

clean:
	rm -f $(TARGET)