CUDACXX := circle
# this discovers the top-level directory of ubu which is also its include path
UBU_INC_PATH := $(shell git rev-parse --show-toplevel)
# this discovers the top-level CUDA directory, which is the grandparent directory of nvcc
CUDA_PATH := $(shell dirname $(shell dirname $(shell which nvcc)))
CUDA_INC_PATH := $(CUDA_PATH)/include
CUDA_LIB_PATH := $(CUDA_PATH)/lib64
INCLUDES := -I$(UBU_INC_PATH) -I$(CUDA_INC_PATH)
CCFLAGS := -O3 -std=c++20 -Wall -Werror -ferror-limit=3 $(INCLUDES)
# a cooperative launch needs every block resident: two blocks of 512 threads on a multiprocessor need 64 registers or fewer
CUDACXXFLAGS := --cuda-path=$(CUDA_PATH) $(CCFLAGS) -sm_80 -Xptxas --maxrregcount=64

simple_stable_top_k_after.out: simple_stable_top_k_after.cpp coop_stable_top_k.hpp digits.hpp validate.hpp
	$(CUDACXX) $(CUDACXXFLAGS) simple_stable_top_k_after.cpp -L$(CUDA_LIB_PATH) -lcudart -lfmt -o $@

# this runs simple_stable_top_k_after.out quickly and quietly
test: simple_stable_top_k_after.out
	./$< quick > /dev/null

all: test

clean:
	rm -rf *.o *.out

all_clean: clean
