.PHONY: init download-open-chinese inspect-open-chinese data data-examples data-qijue train train-qijue train-mac train-colab train-qijue-large train-qijue-quick train-smoke sample sample-qijue test lint compile plot compare compare-runs evaluate report clean

VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PIP ?= $(VENV)/bin/pip
PYTEST ?= $(VENV)/bin/pytest
RUFF ?= $(VENV)/bin/ruff
PYTHONPYCACHEPREFIX ?= tmp/pycache
export PYTHONPYCACHEPREFIX
TRAIN_CONFIG ?= configs/pretrain_char_qijue.yaml
RAW_DIR ?= data/raw/open_chinese
PROCESSED_DIR ?= data/processed
DATA_BUILD_FLAGS ?= --quiet
RUN_DIR ?= outputs/runs/qijue_char
MAC_RUN_DIR ?= outputs/runs/qijue_mac_mps
COLAB_RUN_DIR ?= outputs/runs/qijue_colab_cuda
CKPT ?= $(RUN_DIR)/ckpt_best.pt
OPEN_CHINESE_RAW_DIR ?= data/raw/open_chinese
OPEN_CHINESE_START ?= 1
OPEN_CHINESE_END ?= 370
OPEN_CHINESE_REF ?= main
OPEN_CHINESE_WORKERS ?= 8
OPEN_CHINESE_DOWNLOAD_FLAGS ?= --skip-errors
QIJUE_PROCESSED_DIR ?= data/processed/char_qijue

init:
	python -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt

download-open-chinese:
	$(PYTHON) src/scripts/download_open_chinese_poetry.py --out-dir $(OPEN_CHINESE_RAW_DIR) --start-volume $(OPEN_CHINESE_START) --end-volume $(OPEN_CHINESE_END) --ref $(OPEN_CHINESE_REF) --workers $(OPEN_CHINESE_WORKERS) $(OPEN_CHINESE_DOWNLOAD_FLAGS)

inspect-open-chinese:
	$(PYTHON) src/scripts/inspect_poetry_collection.py --raw-dir $(OPEN_CHINESE_RAW_DIR) --out $(OPEN_CHINESE_RAW_DIR)/audit_report.json

data: data-examples

data-examples:
	$(PYTHON) src/scripts/build_char_dataset.py --raw-dir data/examples --out-dir $(PROCESSED_DIR) $(DATA_BUILD_FLAGS)

data-qijue:
	$(PYTHON) src/scripts/build_poetry_collection_dataset.py --raw-dir $(OPEN_CHINESE_RAW_DIR) --out-dir $(QIJUE_PROCESSED_DIR) --style 七言绝句 --dynasty 唐,宋

train: train-qijue

train-qijue: data-qijue
	$(PYTHON) src/train_pretrain.py --config $(TRAIN_CONFIG)

train-mac: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_char_qijue_mps.yaml

train-colab: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_char_qijue_cuda.yaml

train-qijue-quick: data-qijue
	$(PYTHON) -u src/train_pretrain.py --config configs/pretrain_char_qijue_quick.yaml

train-qijue-plus: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_char_qijue_plus.yaml

train-qijue-large: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_char_qijue_large.yaml

train-smoke: data
	$(PYTHON) src/train_pretrain.py --config configs/smoke_test.yaml

sample:
	$(PYTHON) src/sample_regulated.py --ckpt $(CKPT) --style 七言绝句 --dynasty 唐 --topic 春雨 --first-line 春风一夜到江城，

sample-qijue:
	$(PYTHON) src/sample_regulated.py --ckpt $(CKPT) --style 七言绝句 --dynasty 唐 --topic 春雨 --first-line 春风一夜到江城，

test:
	$(PYTEST)

lint:
	$(RUFF) check .

compile:
	$(PYTHON) -m compileall src tests

plot:
	$(PYTHON) src/scripts/plot_loss.py --metrics $(RUN_DIR)/metrics.jsonl

compare:
	$(PYTHON) src/scripts/compare_checkpoints.py --ckpt-dir $(RUN_DIR) --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风

compare-runs:
	$(PYTHON) src/scripts/compare_training_runs.py --run MacBook-MPS=$(MAC_RUN_DIR) --run Colab-CUDA=$(COLAB_RUN_DIR) --out outputs/comparisons/mac_vs_colab.md

evaluate:
	$(PYTHON) src/scripts/evaluate_generation.py --ckpt $(CKPT) --raw-dir $(RAW_DIR)

report:
	$(PYTHON) src/scripts/make_demo_report.py --run-dir $(RUN_DIR)

report-full:
	$(PYTHON) src/scripts/make_comprehensive_report.py --run-dir $(RUN_DIR)

clean:
	rm -rf tmp .cache __pycache__ .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete 2>/dev/null || true
	rm -rf data/processed outputs
	@echo "cleaned caches, processed datasets, and training outputs"
