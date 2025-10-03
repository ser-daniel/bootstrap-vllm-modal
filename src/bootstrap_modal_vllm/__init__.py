"""
bootstrap-modal-vllm: A template for deploying custom vLLM inference endpoints on Modal.

This package provides a production-ready template for deploying any HuggingFace
model with vLLM on Modal's serverless GPU infrastructure.

Key Components:
- api.py: Modal app with FastAPI endpoints for inference
- settings.py: Configuration management with environment variable support
- prompt.py: Flexible prompt formatting utilities
- chunking.py: Semantic HTML/text chunking for long documents
- tokens.py: Token counting utilities

Quick Start:
    1. Install: pip install -e .
    2. Configure: cp .env.example .env (edit as needed)
    3. Deploy: modal deploy src/bootstrap_modal_vllm/api.py

For detailed documentation, see README.md
"""

__version__ = "0.1.0"
__author__ = "misthedge"

# Export key components for programmatic use
from bootstrap_modal_vllm.models import (
    GenerateRequest,
    GenerateResponse,
    Message,
    BatchGenerateRequest,
    BatchGenerateResponse,
)
from bootstrap_modal_vllm.settings import (
    Defaults,
    ModelBaseSettings,
    ModelEngineSettings,
    ModelSamplingParams,
    ModelChunkingParams,
    PromptSettings,
    ModalGPUSettings,
    ModalContainerSettings,
    defaults,
)

__all__ = [
    # Version info
    "__version__",
    "__author__",
    # Settings
    "Defaults",
    "ModelBaseSettings",
    "ModelEngineSettings",
    "ModelSamplingParams",
    "ModelChunkingParams",
    "PromptSettings",
    "ModalGPUSettings",
    "ModalContainerSettings",
    "defaults",
    # Models
    "GenerateRequest",
    "GenerateResponse",
    "Message",
    "BatchGenerateRequest",
    "BatchGenerateResponse",
]
