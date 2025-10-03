"""
Modal image configuration.

This module defines the container image and dependencies for the Modal deployment.
Separate from api.py for better organization and easier customization.
"""

import os

import modal

from bootstrap_modal_vllm.settings import defaults


def get_vllm_version() -> str:
    """Get vLLM version from environment or use default."""
    return os.getenv("VLLM_VERSION", "0.9.1")


def get_cuda_version() -> str:
    """Get CUDA version from environment or use default."""
    return os.getenv("CUDA_VERSION", "cu128")


def create_vllm_image() -> modal.Image:
    """
    Create the Modal image with all required dependencies.

    The image includes:
    - vLLM for high-performance inference
    - FastAPI for web endpoints
    - Transformers for model loading
    - HuggingFace Hub with fast transfer
    - Optional dependencies (BeautifulSoup, lxml for HTML processing)

    Returns:
        Configured Modal image
    """
    vllm_version = get_vllm_version()
    cuda_version = get_cuda_version()

    # Core dependencies
    core_packages = [
        "fastapi[standard]",
        "transformers",
        f"vllm=={vllm_version}",
        "huggingface_hub[hf_transfer]==0.32.0",
    ]

    # Optional: Add flashinfer if available for your CUDA version
    # This improves performance but may not be available for all configurations
    optional_packages = []
    if vllm_version == "0.9.1" and cuda_version == "cu128":
        optional_packages.append("flashinfer-python==0.2.6.post1")

    # Optional: HTML processing dependencies (can be removed if not needed)
    html_packages = ["beautifulsoup4", "lxml", "aiohttp"]

    # Combine all packages
    all_packages = core_packages + optional_packages + html_packages

    image = (
        modal.Image.debian_slim()
        .pip_install(
            *all_packages,
            extra_index_url=f"https://download.pytorch.org/whl/{cuda_version}",
        )
        .env(
            {
                # Enable fast model downloads
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                # Cache directory for HuggingFace models
                "HF_HUB_CACHE": defaults.base.path,
                # Use vLLM v1 API
                "VLLM_USE_V1": "1",
                # Optional: Set logging level
                "VLLM_LOGGING_LEVEL": os.getenv("VLLM_LOGGING_LEVEL", "INFO"),
            }
        )
        .add_local_python_source("bootstrap_modal_vllm")
    )

    return image


def create_volumes() -> dict[str, modal.Volume]:
    """
    Create persistent volumes for model and cache storage.

    Returns:
        Dictionary mapping mount paths to Modal volumes
    """
    model_volume_name = os.getenv("MODEL_CACHE_VOLUME", "hf-hub-cache")
    vllm_volume_name = os.getenv("VLLM_CACHE_VOLUME", "vllm-cache")

    return {
        "/vol/model": modal.Volume.from_name(model_volume_name, create_if_missing=True),
        "/root/.cache/vllm": modal.Volume.from_name(
            vllm_volume_name, create_if_missing=True
        ),
    }


# Create the image and volumes
image = create_vllm_image()
volumes = create_volumes()

# Export model cache volume separately for download function
model_cache = volumes["/vol/model"]
vllm_cache_vol = volumes["/root/.cache/vllm"]
