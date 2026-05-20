.PHONY: init download-data data train-smoke sample test lint compile plot compare evaluate report ui

CACHE_DIR ?= /tmp/tiny-poetry-gpt-cache
PYTHON_CACHE_ENV = PYTHONPYCACHEPREFIX=$(CACHE_DIR)/pycache
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PIP ?= $(VENV)/bin/pip
PYTEST ?= $(VENV)/bin/pytest
RUFF ?= $(VENV)/bin/ruff

init:
	python -m venv $(VENV)
	echo 'export PYTHONPYCACHEPREFIX=$(CACHE_DIR)/pycache' >> $(VENV)/bin/activate
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt

download-data:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/download_classical_poems.py --out data/raw/classical_poems.txt --shards 10 --limit 10000

data:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/build_char_dataset.py --raw-dir data/examples --out-dir data/processed

train-smoke: data
	$(PYTHON_CACHE_ENV) $(PYTHON) train_pretrain.py --config configs/smoke_test.yaml

sample:
	$(PYTHON_CACHE_ENV) $(PYTHON) sample.py --ckpt outputs/runs/smoke/ckpt_final.pt --theme GPU --style 五言绝句 --mood 热血

test:
	$(PYTHON_CACHE_ENV) $(PYTEST)

lint:
	$(RUFF) check .

compile:
	$(PYTHON_CACHE_ENV) $(PYTHON) -m compileall app model scripts tests training sample.py train_pretrain.py

plot:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/plot_loss.py --metrics outputs/runs/smoke/metrics.jsonl

compare:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/compare_checkpoints.py --ckpt-dir outputs/runs/smoke --theme Transformer --style 七言绝句 --mood 星空感

evaluate:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/evaluate_generation.py --ckpt outputs/runs/smoke/ckpt_final.pt --raw-dir data/examples

report:
	$(PYTHON_CACHE_ENV) $(PYTHON) scripts/make_demo_report.py --run-dir outputs/runs/smoke

ui:
	$(PYTHON_CACHE_ENV) $(PYTHON) app/gradio_app.py --ckpt-dir outputs/runs/smoke
