CC = clang
CFLAGS_COMMON  = -Wall -Wextra -std=c11
CFLAGS_DEBUG   = $(CFLAGS_COMMON) -O0 -g -fsanitize=address,undefined
CFLAGS_RELEASE = $(CFLAGS_COMMON) -O2
LDLIBS = -lm

SRC   = src/main.c	src/model.c
BUILD = build

.PHONY: debug release test clean

debug:
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_DEBUG) $(SRC) -o $(BUILD)/tiny $(LDLIBS)

release:
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_RELEASE) $(SRC) -o $(BUILD)/tiny $(LDLIBS)

test:
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_DEBUG) tests/test_ops.c -o $(BUILD)/test_ops $(LDLIBS)
	./$(BUILD)/test_ops

clean:
	rm -rf $(BUILD)