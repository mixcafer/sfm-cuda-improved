CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_120
PYTHON ?= python3
CUDAFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-fPIC
LIBS := libsift_cuda.so libphoto_cuda.so libgpu_pairs.so libgpu_global.so \
        libgpu_correspondences.so libgpu_tracks.so libgpu_pnp.so libgpu_ba.so libmodel_io.so

.PHONY: all resident test clean
all: $(LIBS)
resident: all

libsift_cuda.so libphoto_cuda.so libgpu_pairs.so: CUDAFLAGS += --use_fast_math
libgpu_ba.so libgpu_global.so: LDLIBS += -lcusolver -lcublas
lib%.so: %.cu
	$(NVCC) $(CUDAFLAGS) -shared $< $(LDLIBS) -o $@

libmodel_io.so: model_io.cpp
	$(CXX) -O3 -std=c++17 -fPIC -shared $< -o $@

test: all
	$(PYTHON) test_model_io.py
	$(PYTHON) test_gpu_pairs.py
	$(PYTHON) test_gpu_tracks.py --graph
	$(PYTHON) test_resident.py

clean:
	$(RM) $(LIBS)
