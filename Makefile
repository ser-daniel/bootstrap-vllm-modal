.PHONY: help install install-dev test lint format clean build run docker-build docker-run docker-dev

# Default target
help: ## Show this help message
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies
	uv sync --no-dev

install-dev: ## Install development dependencies
	uv sync --all-extras

test: ## Run tests
	uv run pytest tests/ -v --cov=src --cov-report=xml --cov-report=term-missing

lint: ## Run linting tools
	uv run black --check src/ tests/
	uv run isort --check-only src/ tests/
	uv run flake8 src/ tests/
	uv run mypy src/
	uv run bandit -r src/
	uv run safety check

format: ## Format code
	uv run black src/ tests/
	uv run isort src/ tests/

clean: ## Clean up build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pyd" -delete
	find . -type f -name ".coverage" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf build/ dist/ htmlcov/ .coverage coverage.xml

build: ## Build the package
	uv build

run: ## Run the application
	uv run python -m solo_reader_lm.main

docker-build: ## Build Docker image
	docker build -t solo-reader-lm:latest .

docker-build-dev: ## Build Docker development image
	docker build --target development -t solo-reader-lm:dev .

docker-run: ## Run Docker container
	docker run -p 8000:8000 solo-reader-lm:latest

docker-dev: ## Run development environment with docker-compose
	docker-compose up --build

docker-prod: ## Run production environment with docker-compose
	docker-compose --profile production up --build

docker-clean: ## Clean up Docker images and containers
	docker-compose down -v
	docker system prune -f

pre-commit: ## Run pre-commit hooks
	uv run pre-commit run --all-files

update: ## Update dependencies
	uv sync --upgrade

lock: ## Update lock file
	uv lock --upgrade 