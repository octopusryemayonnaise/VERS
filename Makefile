# Makefile for VERS
# Usage:
#   make format   # auto-fix import order, dead code, and style
#   make lint     # type-check + verify formatting/style (no writes)
#   make repro-help  # targets that rebuild the paper results (reproduce.mk)
#
# All tools run through `uv run` so they use the project's .venv.

LINT_DIRS := src

include reproduce.mk

.PHONY: lint format rl-setup rl-check rl-pins

lint:
	uv run mypy $(LINT_DIRS)
	uv run ruff check $(LINT_DIRS)
	uv run ruff format --check --diff $(LINT_DIRS)

format:
	uv run ruff check --fix $(LINT_DIRS)
	uv run ruff format $(LINT_DIRS)

# ---------------------------------------------------------------------------
# Stage-2 RL environment. Separate venv on purpose — sglang downgrades torch to a
# cu12 build, which has no sm_120 kernels and would break this box's GPU and vLLM.
# ---------------------------------------------------------------------------
rl-setup:
	bash scripts/setup_rl_stack.sh

rl-check:
	bash scripts/setup_rl_stack.sh --check

# Regenerate requirements/rl.txt from requirements/rl.in.
rl-pins:
	uv pip compile requirements/rl.in --python-version 3.11 \
		--extra-index-url https://download.pytorch.org/whl/cu124 \
		--index-strategy unsafe-best-match -o requirements/rl.txt
