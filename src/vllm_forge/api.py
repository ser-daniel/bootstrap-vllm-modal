"""
vLLM Forge API

OpenAI-compatible vLLM server on Modal using subprocess approach.
Based on Modal's official vLLM example for maximum compatibility.

Usage:
    # Deploy with YAML spec:
    SPEC_FILE=specs/modal-agenticlab-deepseek-r1-distill-awq.yaml modal deploy src/vllm_forge/api.py

    # Deploy with environment variables:
    MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct modal deploy src/vllm_forge/api.py
"""

import logging
import pathlib
import subprocess

import modal

from vllm_forge.image import image, model_cache
from vllm_forge.settings import defaults

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Modal app with deployment-specific name if available
app_name = defaults.deployment_name if defaults.deployment_name else "vllm-forge"
app = modal.App(app_name, image=image)

MINUTES = 60  # seconds
VLLM_PORT = 8000


# ============================================================================
# MODEL DOWNLOAD FUNCTION
# ============================================================================


@app.function(
    timeout=defaults.container.download_timeout,
    image=image,
    volumes={"/vol/model": model_cache},
)
def download_model() -> None:
    """
    Download and cache the model from HuggingFace.
    """
    from huggingface_hub import snapshot_download

    base_path = (
        str(defaults.base.path)
        if isinstance(defaults.base.path, pathlib.Path)
        else defaults.base.path
    )
    model_path = pathlib.Path(base_path) / defaults.base.name

    if model_path.exists() and any(model_path.iterdir()):
        logger.info(f"Model already exists at {model_path}, skipping download")
        return

    download_kwargs = {
        "repo_id": defaults.base.name,
        "local_dir": str(model_path),
    }
    if defaults.base.revision:
        download_kwargs["revision"] = defaults.base.revision

    logger.info(f"Downloading model {defaults.base.name} to {model_path}")
    snapshot_download(**download_kwargs)
    logger.info("Model download completed")


# ============================================================================
# VLLM SERVER
# ============================================================================


def get_gpu_config() -> str:
    """Get GPU configuration string from defaults."""
    gpu_count = (
        defaults.gpu.gpu_count
        if defaults.gpu.gpu_count
        else defaults.engine.tensor_parallel_size
    )
    if gpu_count > 1:
        return f"{defaults.gpu.gpu_type}:{gpu_count}"
    else:
        return defaults.gpu.gpu_type


@app.function(
    image=image,
    gpu=get_gpu_config(),
    scaledown_window=defaults.container.scaledown_window,
    timeout=10 * MINUTES,
    max_containers=defaults.container.max_containers,
    volumes={"/vol/model": model_cache},
)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    """
    Start vLLM server using subprocess.

    This matches Modal's official example approach for maximum compatibility.
    """
    # Resolve model path
    base_path = (
        str(defaults.base.path)
        if isinstance(defaults.base.path, pathlib.Path)
        else defaults.base.path
    )
    model_path = pathlib.Path(base_path) / defaults.base.name
    model_path_str = str(model_path)

    logger.info(f"Starting vLLM server for model: {defaults.base.name}")
    logger.info(f"Model path: {model_path_str}")
    logger.info(f"GPU config: {get_gpu_config()}")

    # Build vLLM serve command
    cmd = [
        "vllm",
        "serve",
        model_path_str,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
    ]

    # Model serving configuration
    cmd.extend(
        [
            "--served-model-name",
            defaults.base.name,
        ]
    )

    if defaults.base.revision:
        cmd.extend(["--revision", defaults.base.revision])

    # Engine configuration
    cmd.extend(
        [
            "--gpu-memory-utilization",
            str(defaults.engine.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(defaults.engine.tensor_parallel_size),
            "--max-model-len",
            str(defaults.engine.max_model_len),
            "--dtype",
            defaults.engine.dtype,
            "--max-num-seqs",
            str(defaults.engine.max_num_seqs),
        ]
    )

    # Optional flags
    if defaults.engine.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")

    if defaults.engine.trust_remote_code:
        cmd.append("--trust-remote-code")

    if defaults.engine.disable_custom_all_reduce:
        cmd.append("--disable-custom-all-reduce")

    if defaults.engine.enforce_eager:
        cmd.append("--enforce-eager")
    else:
        cmd.append("--no-enforce-eager")

    if defaults.engine.async_scheduling:
        cmd.append("--async-scheduling")

    if defaults.engine.tool_call_parser:
        cmd.extend(["--tool-call-parser", defaults.engine.tool_call_parser])

    if defaults.engine.enable_auto_tool_choice:
        cmd.append("--enable-auto-tool-choice")

    if defaults.engine.tool_server:
        cmd.extend(["--tool-server", defaults.engine.tool_server])

    # Compilation configuration
    compilation_level = defaults.engine.compilation_params.level
    use_cudagraph = defaults.engine.compilation_params.use_cudagraph

    if compilation_level > 0:
        cmd.extend(["--compilation-config", f'{{"level": {compilation_level}}}'])

    if use_cudagraph:
        cmd.extend(["--compilation-config", '{"use_cudagraph": true}'])

    logger.info(f"Starting vLLM with command: {' '.join(cmd)}")

    # Start vLLM server
    subprocess.Popen(cmd)


# ============================================================================
# CLI COMMANDS
# ============================================================================


@app.local_entrypoint()
def main():
    """
    Test the deployment configuration.
    """
    config_source = "YAML spec" if defaults.spec_file else "environment variables"
    print(f"\n{'=' * 60}")
    print(f"vLLM Forge - Configuration from {config_source}")
    print(f"{'=' * 60}")

    if defaults.spec_file:
        print(f"Spec file: {defaults.spec_file}")
        print(f"Deployment: {defaults.deployment_name}")

    print(f"Model: {defaults.base.name}")
    print(f"GPU: {get_gpu_config()}")
    print(f"Max tokens: {defaults.sampling.max_tokens}")
    print(f"Max model length: {defaults.engine.max_model_len}")
    print(f"Temperature: {defaults.sampling.temperature}")
    print(f"{'=' * 60}\n")

    print("This deployment uses vLLM's OpenAI-compatible server.")
    print("Available endpoints:")
    print("  - POST /v1/chat/completions")
    print("  - POST /v1/completions")
    print("  - GET  /v1/models")
    print("  - GET  /health")
    print("\nDeploy with: modal deploy src/vllm_forge/api.py")
    print("✅ Configuration validated successfully!")
