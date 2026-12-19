CC ?= gcc
CXX ?= g++
PYTHON ?= python3

EQUIX_DIR := third_party/tor_equix
REF_SOURCES := \
	native/equix_shim.c \
	$(EQUIX_DIR)/src/context.c \
	$(EQUIX_DIR)/src/equix.c \
	$(EQUIX_DIR)/src/solver.c \
	$(EQUIX_DIR)/hashx/src/blake2.c \
	$(EQUIX_DIR)/hashx/src/compiler.c \
	$(EQUIX_DIR)/hashx/src/compiler_x86.c \
	$(EQUIX_DIR)/hashx/src/context.c \
	$(EQUIX_DIR)/hashx/src/hashx.c \
	$(EQUIX_DIR)/hashx/src/program.c \
	$(EQUIX_DIR)/hashx/src/program_exec.c \
	$(EQUIX_DIR)/hashx/src/siphash.c \
	$(EQUIX_DIR)/hashx/src/siphash_rng.c \
	$(EQUIX_DIR)/hashx/src/virtual_memory.c

REF_CFLAGS := -O3 -shared -fPIC -DHASHX_SIZE=8 \
	-I$(EQUIX_DIR)/include \
	-I$(EQUIX_DIR)/hashx/include \
	-I$(EQUIX_DIR)/hashx/src \
	-I$(EQUIX_DIR)/src

.PHONY: all ref cuda test clean

all: ref cuda

ref: libequix_ref.so

libequix_ref.so: $(REF_SOURCES) native/equix_shim.c
	$(CC) $(REF_CFLAGS) -o $@ $(REF_SOURCES)

cuda:
	$(PYTHON) tools/compile_kernel.py --arch sm_75 \
		--ptx equix_solver/equix_kernel.ptx \
		--cubin equix_solver/equix_kernel_sm75.cubin

test: libequix_ref.so
	$(PYTHON) tests/run_cpu_tests.py

clean:
	rm -f libequix_ref.so
	rm -rf equix_solver/__pycache__ tests/__pycache__ tools/__pycache__
