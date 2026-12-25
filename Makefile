PYTHON ?= python3
JOBS ?= 6
CAPABILITY ?= $(shell $(PYTHON) -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')
ARCH ?= sm_$(subst .,,$(CAPABILITY))
export TORCH_CUDA_ARCH_LIST ?= $(CAPABILITY)
export MAX_JOBS ?= $(JOBS)

.PHONY: all sfm backend test clean
all: sfm backend

sfm:
	$(MAKE) -C fast_sfm -j$(JOBS) ARCH=$(ARCH) PYTHON=$(PYTHON)

backend:
	$(PYTHON) scripts/build_backend.py build_ext --inplace

test: all
	$(MAKE) -C fast_sfm test ARCH=$(ARCH) PYTHON=$(PYTHON)
	$(PYTHON) -m unittest discover -s tests -v

clean:
	$(MAKE) -C fast_sfm clean
	$(RM) -r third_party/InstantGS/build
	$(RM) third_party/InstantGS/*.so
