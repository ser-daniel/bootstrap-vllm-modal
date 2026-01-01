"""
Modal image configuration.

This module defines the container image and dependencies for the Modal deployment.
Separate from api.py for better organization and easier customization.
"""

import os
import pathlib

import modal

from vllm_forge.settings import defaults


def get_vllm_version() -> str:
    """Get vLLM version from environment or use default."""
    return os.getenv("VLLM_VERSION", "0.13.0")


def get_cuda_version() -> str:
    """Get CUDA version from environment or use default."""
    return os.getenv("CUDA_VERSION", "cu129")


def create_vllm_image() -> modal.Image:
    """
    Create the Modal image with all required dependencies.

    The image includes:
    - vLLM for high-performance inference
    - FastAPI for web endpoints
    - Transformers for model loading
    - HuggingFace Hub with fast transfer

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
        "huggingface_hub[hf_transfer]>=0.32.0",
    ]

    # Optional: Add flashinfer if available for your CUDA version
    optional_packages = []
    if vllm_version == "0.11.2" and cuda_version == "cu128":
        optional_packages.append("flashinfer-python==0.5.2")

    # Combine all packages
    all_packages = core_packages + optional_packages

    # Local specs directory (on the host)
    specs_dir = defaults.local_dir / "specs"
    spec_file = defaults.spec_file

    # Build environment variables for the container
    env_vars = {
        # Enable fast model downloads
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        # Cache directory for HuggingFace models
        "HF_HUB_CACHE": defaults.base.path,
        # Use vLLM v1 API
        "VLLM_USE_V1": "1",
        # Set CUDA_HOME for FlashInfer JIT compilation
        "CUDA_HOME": "/usr/local/cuda",
        # Optional: Set logging level
        "VLLM_LOGGING_LEVEL": os.getenv("VLLM_LOGGING_LEVEL", "INFO"),
    }

    # If SPEC_FILE is set, include it in the container environment
    spec_file_env = os.getenv("SPEC_FILE")
    if spec_file_env:
        env_vars["SPEC_FILE"] = spec_file_env

    # Install CUDA toolkit for FlashInfer JIT compilation (required for vLLM v1)
    image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04")
        .run_commands(
            "apt-get update",
            "DEBIAN_FRONTEND=noninteractive apt-get install -y git software-properties-common curl tzdata",
        )
        .run_commands(
            "add-apt-repository -y ppa:deadsnakes/ppa",
            "apt-get update",
        )
        .run_commands(
            "DEBIAN_FRONTEND=noninteractive apt-get install -y python3.11 python3.11-dev",
        )
        .run_commands(
            "curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11",
            "ln -sf /usr/bin/python3.11 /usr/bin/python",
        )
        .pip_install(
            *all_packages,
            extra_index_url=f"https://download.pytorch.org/whl/{cuda_version}",
        )
        .env(env_vars)
        .add_local_python_source("vllm_forge")
    )

    # Add the entire specs directory if it exists
    if specs_dir.exists():
        image = image.add_local_dir(
            local_path=str(specs_dir),
            remote_path="/specs",
        )

    # Explicitly add the SPEC_FILE used for this deployment, if available.
    # This ensures per-model generated specs are always present in the container,
    # even if Modal reuses a cached image.
    if spec_file is not None:
        spec_path = spec_file
        if not isinstance(spec_path, pathlib.Path):
            spec_path = pathlib.Path(str(spec_path))
        if not spec_path.is_absolute():
            spec_path = defaults.local_dir / spec_path
        if spec_path.exists():
            image = image.add_local_file(
                local_path=str(spec_path),
                remote_path=f"/specs/{spec_path.name}",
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
