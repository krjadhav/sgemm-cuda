BUILD_DIR ?= build
ARCH ?= 80
JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: all configure build clean bench

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$(ARCH)

build: configure
	cmake --build $(BUILD_DIR) -j $(JOBS)

bench: build
	./scripts/bench.sh

clean:
	rm -rf $(BUILD_DIR)
