CC ?= gcc
CXX ?= g++
NVCC ?= nvcc

EQUIX_DIR := third_party/tor_equix
OBJ := build/obj

TOR_C := \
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

REF_C := native/equix_shim.c $(TOR_C)
REF_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(REF_C))
HOST_OBJS := $(REF_OBJS) $(OBJ)/src/hashx_jit.o $(OBJ)/src/sass_jit.o \
	$(OBJ)/src/cuda_driver.o $(OBJ)/src/main.o

CFLAGS ?= -O3
CFLAGS += -fPIC -DHASHX_SIZE=8 \
	-I$(EQUIX_DIR)/include -I$(EQUIX_DIR)/hashx/include \
	-I$(EQUIX_DIR)/hashx/src -I$(EQUIX_DIR)/src -Inative -Isrc
CXXFLAGS ?= -O3
CXXFLAGS += -std=c++17 -fPIC -DHASHX_SIZE=8 \
	-I$(EQUIX_DIR)/include -I$(EQUIX_DIR)/hashx/include \
	-I$(EQUIX_DIR)/hashx/src -I$(EQUIX_DIR)/src -Inative -Isrc
LDLIBS += -ldl -pthread

.PHONY: all host ref kernels test clean

all: host

host: bin/equix-solver

ref: libequix_ref.so

bin/equix-solver: $(HOST_OBJS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ $(HOST_OBJS) $(LDLIBS)

libequix_ref.so: $(REF_OBJS)
	$(CC) -shared -o $@ $(REF_OBJS)

$(OBJ)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Optional: only needed after editing cuda/equix_kernel.cu. The checked-in
# PTX/CUBIN under kernels/ is what the host uses by default.
kernels:
	@mkdir -p kernels
	$(NVCC) -std=c++17 -arch=sm_75 -O3 -ptx cuda/equix_kernel.cu \
		-o kernels/equix_kernel.ptx
	$(NVCC) -std=c++17 -arch=sm_75 -O3 -cubin cuda/equix_kernel.cu \
		-o kernels/equix_kernel_sm75.cubin

build/tests/test_ref: $(REF_OBJS) $(OBJ)/src/hashx_jit.o $(OBJ)/src/sass_jit.o tests/test_ref.c
	@mkdir -p build/tests
	$(CC) $(CFLAGS) -o $@ tests/test_ref.c $(REF_OBJS) $(OBJ)/src/hashx_jit.o $(OBJ)/src/sass_jit.o

build/tests/cpu_mirror: tests/cpu_mirror.cpp cuda/equix_kernel.cu libequix_ref.so
	@mkdir -p build/tests
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/cpu_mirror.cpp \
		-L. -lequix_ref -Wl,-rpath,'$$ORIGIN/../..'

test: host build/tests/test_ref build/tests/cpu_mirror
	./tests/run_tests.sh

clean:
	rm -rf build bin libequix_ref.so
