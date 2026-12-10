CC = clang
CFLAGS_COMMON  = -Wall -Wextra -std=c11
CFLAGS_DEBUG   = $(CFLAGS_COMMON) -O0 -g -fsanitize=address,undefined
CFLAGS_RELEASE = $(CFLAGS_COMMON) -O2
LDLIBS = -lm

# engine sources, without main.c (the tests have their own main)
LIB   = src/model.c src/ops.c src/tokenizer.c src/sampler.c
HDRS  = $(wildcard src/*.h) $(wildcard tests/*.h)
BUILD = build
PY    = python3

.PHONY: debug release test bench print-flags data clean

# ./build/tiny        engine with sanitizers, for development
debug: $(LIB) src/main.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_DEBUG) src/main.c $(LIB) -o $(BUILD)/tiny $(LDLIBS)

# ./build/tiny        optimized, the only build to benchmark
release: $(LIB) src/main.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_RELEASE) src/main.c $(LIB) -o $(BUILD)/tiny $(LDLIBS)

# every op, then the whole model, against the PyTorch reference (debug flags)
test: $(LIB) $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_DEBUG) tests/test_ops.c src/ops.c -o $(BUILD)/test_ops $(LDLIBS)
	$(CC) $(CFLAGS_DEBUG) tests/test_model.c $(LIB) -o $(BUILD)/test_model $(LDLIBS)
	./$(BUILD)/test_ops
	./$(BUILD)/test_model

# ./build/bench       benchmark binary, built with the release flags (see bench/run.py)
bench: $(LIB) bench/bench.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS_RELEASE) bench/bench.c $(LIB) -o $(BUILD)/bench $(LDLIBS)

print-flags:
	@echo $(CFLAGS_RELEASE)

# regenerate models/*.bin and ref/ from the checkpoint (needs the .venv)
data:
	$(PY) tools/export_model.py
	$(PY) tools/export_tok.py
	$(PY) tools/export_ref.py

clean:
	rm -rf $(BUILD)
