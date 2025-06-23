# Use Python 3.11 slim as base image
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set working directory
WORKDIR /app

# Copy uv configuration files first for better caching
COPY pyproject.toml uv.lock ./

# Create a virtual environment
RUN uv venv /opt/venv

# Set the virtual environment as the active environment
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Install dependencies using uv (this layer will be cached if dependencies don't change)
RUN uv sync --frozen --no-dev

# Copy source code
COPY src/ ./src/
COPY README.md ./

# Install the package in editable mode
RUN uv pip install -e .

# Development stage
FROM base as development

# Install development dependencies
RUN uv sync --frozen

# Expose port for development server
EXPOSE 8000

# Default command for development
CMD ["python", "-m", "solo_reader_lm.main"]

# Production stage
FROM base as production

# Create non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Change ownership of the app directory
RUN chown -R appuser:appuser /app /opt/venv

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=10)" || exit 1

# Default command for production
CMD ["python", "-m", "solo_reader_lm.main"] 