# ============================================
# Makefile — NLP34 Fact Verification
# ============================================
# Unified command interface for all project tasks.
#
# Usage:
#   make install     Install dependencies
#   make serve       Start the API locally
#   make test        Run all tests
#   make lint        Run linter
#   make evaluate    Run evaluation script
#   make docker-up   Start Docker stack
#   make docker-down Stop Docker stack
#   make clean       Remove caches and temp files
# ============================================

.PHONY: install serve test lint evaluate docker-up docker-down clean help

# Default target
help:
	@echo.
	@echo   NLP34 Fact Verification - Available Commands
	@echo   =============================================
	@echo   make install       Install Python dependencies
	@echo   make serve         Start FastAPI server (port 8000)
	@echo   make test          Run all unit tests
	@echo   make test-cov      Run tests with coverage
	@echo   make lint          Run Ruff linter
	@echo   make evaluate      Run model evaluation
	@echo   make mlflow        Run MLflow experiment
	@echo   make visualize     Generate chain visualization
	@echo   make docker-up     Start Docker stack
	@echo   make docker-down   Stop Docker stack
	@echo   make clean         Remove caches and temp files
	@echo.

# ===== Setup =====
install:
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e ".[dev]"

# ===== Development =====
serve:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	python -m pytest tests/ -v --tb=short

test-cov:
	python -m pytest tests/ -v --tb=short --cov=src --cov-report=html --cov-report=term

lint:
	ruff check src/ tests/ scripts/ --ignore E501

lint-fix:
	ruff check src/ tests/ scripts/ --ignore E501 --fix

# ===== ML Pipeline =====
evaluate:
	python scripts/evaluate.py --max_samples 2000

evaluate-lora:
	python scripts/evaluate.py --use_lora --max_samples 2000

mlflow:
	python scripts/run_mlflow_experiment.py

visualize:
	python scripts/visualize_chain.py --claim "The Eiffel Tower is in Paris"

train:
	python scripts/train_lora.py

# ===== Docker =====
docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-build:
	docker build -t fact-verification .

docker-logs:
	docker-compose logs -f api

# ===== DVC =====
dvc-repro:
	dvc repro

dvc-dag:
	dvc dag

dvc-metrics:
	dvc metrics show

# ===== Cleanup =====
clean:
	@if exist __pycache__ rmdir /s /q __pycache__
	@if exist .pytest_cache rmdir /s /q .pytest_cache
	@if exist htmlcov rmdir /s /q htmlcov
	@if exist .ruff_cache rmdir /s /q .ruff_cache
	@for /d /r . %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d"
	@echo Cleaned up cache files.
