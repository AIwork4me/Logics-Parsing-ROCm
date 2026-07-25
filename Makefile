.PHONY: demo test install smoke eval-linux

PLATFORM ?= linux-rocm
VERSION  ?= v16
REVISION ?= 2b161d0
MODEL_ID ?= logics-parsing-v2
BACKEND  ?= vllm
SERVER_URL ?= http://127.0.0.1:8000/v1
API_MODEL_NAME ?= logics-parsing-v2
CDM ?= 1
RESUME ?= 0
CDM_FLAG = $(if $(filter 1,$(CDM)),--cdm,)
RESUME_FLAG = $(if $(filter 1,$(RESUME)),--skip-existing,)

install:
	pip install -e ".[dev]"
	pip install omnidocbench-rocm

check-env:
	bash adapter/setup/check_env.sh

download-weights:
	python adapter/setup/download_model.py

demo:
	python adapter/run_adapter.py --img-dir examples --out-dir /tmp/demo_out --platform linux-rocm --backend smoke

test:
	python -m pytest -q -m "not gpu"

eval-linux:
	omnidocbench-rocm run --stage all --platform linux-rocm --version $(VERSION) --revision $(REVISION) \
	  --adapter adapter/run_adapter.py --model-id $(MODEL_ID) \
	  --backend $(BACKEND) --server-url $(SERVER_URL) --api-model-name $(API_MODEL_NAME) \
	  --git-commit $$(git rev-parse HEAD) --results-dir results/omnidocbench/$(VERSION)/linux-rocm \
	  $(CDM_FLAG) $(RESUME_FLAG)
