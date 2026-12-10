CUDACXX := circle
# this discovers the top-level directory of ubu which is also its include path
UBU_INC_PATH := $(shell git rev-parse --show-toplevel)
# this discovers the top-level CUDA directory, which is the grandparent directory of nvcc
CUDA_PATH := $(shell dirname $(shell dirname $(shell which nvcc)))
CUDA_INC_PATH := $(CUDA_PATH)/include
CUDA_LIB_PATH := $(CUDA_PATH)/lib64
INCLUDES := -I$(UBU_INC_PATH) -I$(CUDA_INC_PATH)
CCFLAGS := -std=c++20 -O3 -Wall -Werror -ferror-limit=3 $(INCLUDES)
# this circle (build 208) stops at -sm_80; sm_80 cubins run on this machine's sm_86 parts
CUDACXXFLAGS := --cuda-path=$(CUDA_PATH) $(CCFLAGS) -sm_80

rms_norm.out: rms_norm.cpp measure_bandwidth_of_invocation.hpp validate.hpp
	$(CUDACXX) $(CUDACXXFLAGS) rms_norm.cpp -L$(CUDA_LIB_PATH) -lcudart -lfmt -o $@

test: rms_norm.out
	CUDA_VISIBLE_DEVICES=0 ./$<

sass: rms_norm.out
	cuobjdump -sass rms_norm.out

all: test

clean:
	rm -rf *.o *.out

all_clean: clean
