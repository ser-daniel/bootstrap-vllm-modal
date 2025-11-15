"""
vllm-forge: Multi-model deployment system for vLLM on Modal.

This package provides a production-ready system for deploying single or multiple
HuggingFace models with vLLM on Modal's serverless GPU infrastructure.

Key Components:
- api.py: Modal app with FastAPI endpoints for inference
- multi_deploy.py: Multi-model deployment orchestration
- model_spec.py: YAML/JSON specification system for deployments
- settings.py: Configuration management with environment variable support
- inference.py: Core vLLM inference engine
- prompt.py: Flexible prompt formatting utilities

Quick Start:
    1. Install: pip install -e .
    2. Single model: modal deploy src/vllm_forge/api.py
    3. Multi-model: Create a spec file and use the CLI tools

For detailed documentation, see README.md
"""

__version__ = "0.1.0"
__author__ = "misthedge"

# Export key components for programmatic use
from vllm_forge.models import (
    BatchGenerateRequest,
    BatchGenerateResponse,
    GenerateRequest,
    GenerateResponse,
    Message,
)
from vllm_forge.settings import (
    Defaults,
    ModalContainerSettings,
    ModalGPUSettings,
    ModelBaseSettings,
    ModelEngineSettings,
    ModelSamplingParams,
    PromptSettings,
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
