UV ?= uv
PY := $(UV) run python

# Main experiment: the scaled-down base model (see README, "Reproducing the results").
RUN        ?= runs/base
TRAIN_ARGS ?= --name base --d-model 512 --n-heads 8 --d-ff 2048 --n-layers 3 \
              --max-tokens 4096 --max-steps 7289 --warmup-steps 1000 \
              --eval-every 500 --ckpt-every 500 --keep-ckpts 5
# Reduced Table 3 study: fixed number of steps per variant, two seeds.
ABLATE_ARGS ?= --steps 1500 --warmup 400 --lr-scale 0.5 --seeds 1,2

.PHONY: setup data test test-fast train eval ablate lint format clean

setup:           ## create .venv with torch, sentencepiece, sacrebleu, pytest, ruff
	$(UV) sync --python 3.12

data:            ## download Multi30k (pinned commit, sha256-checked), train BPE, encode
	$(PY) -m transformer.data

test:            ## full test suite (includes slow tests; data tests skip without `make data`)
	$(UV) run pytest -q

test-fast:       ## what CI runs: no slow tests, no tests that need downloaded data
	$(UV) run pytest -q -m "not slow and not data"

train:           ## train the scaled-down base model on Multi30k De->En
	$(PY) -m transformer.train $(TRAIN_ARGS)

eval:            ## sacreBLEU on test2016: last checkpoint and average of the last 5 (§6.1)
	$(PY) -m transformer.evaluate --run $(RUN) --split test --average 1
	$(PY) -m transformer.evaluate --run $(RUN) --split test --average 5

ablate:          ## reduced Table 3 ablation (rows A, B, D, E)
	$(PY) -m transformer.ablate $(ABLATE_ARGS)
	$(PY) -m transformer.ablate $(ABLATE_ARGS) --variants base --seeds 1,2,3

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

clean:
	rm -rf .pytest_cache .ruff_cache
