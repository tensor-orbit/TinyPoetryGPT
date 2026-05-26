.PHONY: init download-open-chinese inspect-open-chinese data data-examples data-qijue data-sft-smoke data-sft-qijue train train-mps-medium train-mps-large train-colab-large train-smoke train-sft-smoke train-sft sample sample-qijue test lint compile plot compare compare-runs evaluate report report-full clean

VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PIP ?= $(VENV)/bin/pip
PYTEST ?= $(VENV)/bin/pytest
RUFF ?= $(VENV)/bin/ruff
PYTHONPYCACHEPREFIX ?= tmp/pycache
export PYTHONPYCACHEPREFIX
RAW_DIR ?= data/raw/open_chinese
PROCESSED_DIR ?= data/processed
DATA_BUILD_FLAGS ?= --quiet
RUN_DIR ?= outputs/runs/qijue_mps_medium
MPS_RUN_DIR ?= outputs/runs/qijue_mps_large
COLAB_RUN_DIR ?= outputs/runs/qijue_colab_large
CKPT ?= $(RUN_DIR)/ckpt_best.pt
OPEN_CHINESE_RAW_DIR ?= data/raw/open_chinese
OPEN_CHINESE_START ?= 1
OPEN_CHINESE_END ?= 370
OPEN_CHINESE_REF ?= main
OPEN_CHINESE_WORKERS ?= 8
OPEN_CHINESE_DOWNLOAD_FLAGS ?= --skip-errors
QIJUE_PROCESSED_DIR ?= data/processed/char_qijue
SFT_SMOKE_PROCESSED_DIR ?= data/processed/sft_smoke
SFT_QIJUE_PROCESSED_DIR ?= data/processed/sft_qijue
SFT_INIT_FROM ?=
SFT_INIT_ARG = $(if $(SFT_INIT_FROM),--init-from $(SFT_INIT_FROM),)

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

data-sft-smoke: data-examples
	$(PYTHON) src/scripts/build_sft_dataset.py --jsonl data/sft_examples/tech_sft_smoke.jsonl --vocab-meta $(PROCESSED_DIR)/meta.json --block-size 64 --out-dir $(SFT_SMOKE_PROCESSED_DIR)

data-sft-qijue: data-qijue
	$(PYTHON) src/scripts/build_sft_dataset.py --raw-dir $(OPEN_CHINESE_RAW_DIR) --vocab-meta $(QIJUE_PROCESSED_DIR)/meta.json --block-size 128 --out-dir $(SFT_QIJUE_PROCESSED_DIR) --style 七言绝句 --dynasty 唐,宋

train: train-mps-medium

train-mps-medium: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_mps_medium.yaml

train-mps-large: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_mps_large.yaml

train-colab-large: data-qijue
	$(PYTHON) src/train_pretrain.py --config configs/pretrain_colab_large.yaml

train-smoke: data
	$(PYTHON) src/train_pretrain.py --config configs/smoke_test.yaml

train-sft-smoke: train-smoke data-sft-smoke
	$(PYTHON) src/train_sft.py --config configs/sft_smoke.yaml

train-sft: data-sft-qijue
	$(PYTHON) src/train_sft.py --config configs/sft_qijue_medium.yaml $(SFT_INIT_ARG)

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
	$(PYTHON) src/scripts/compare_training_runs.py --run MPS-Large=$(MPS_RUN_DIR) --run Colab-Large=$(COLAB_RUN_DIR) --out outputs/comparisons/mps_vs_colab_large.md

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
