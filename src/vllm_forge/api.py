"""
vLLM Forge API

This is the main entry point for deploying vLLM inference on Modal.
It provides REST API endpoints for text generation with any HuggingFace model.

Key Features:
- Single and batch generation
- Streaming support
- Multi-model deployments
- Configurable via environment variables or YAML specs
- Auto-scaling with Modal

Usage:
    modal deploy src/vllm_forge/api.py

    # With custom model:
    MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3 modal deploy src/vllm_forge/api.py
"""

import json
import logging
import os
import pathlib

import modal
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from vllm_forge import __version__
from vllm_forge.image import image, model_cache, volumes
from vllm_forge.inference import create_inference_class
from vllm_forge.models import (
    BatchGenerateRequest,
    BatchGenerateResponse,
    GenerateRequest,
    GenerateResponse,
    HealthCheckResponse,
    Message,
    ModelInfoResponse,
)
from vllm_forge.settings import defaults

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Modal app
app = modal.App(
    "vllm-forge",
    image=image,
)

# Import vLLM components within image context (needed for download function)
with image.imports():
    import time
    import uuid
    from collections.abc import AsyncIterator

    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.config import CompilationConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine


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

    This function is called before the inference engine starts to ensure
    the model is available in the persistent volume.
    """
    from huggingface_hub import snapshot_download

    model_path = pathlib.Path(defaults.base.path) / defaults.base.name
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
# INFERENCE CLASS
# ============================================================================

# Create the Inference class with current configuration
Inference = create_inference_class(app, image, volumes)


# ============================================================================
# HEALTH & INFO ENDPOINTS
# ============================================================================


@app.function(timeout=defaults.container.health_check_timeout)
@modal.web_endpoint(method="GET", label="health")
def health_check() -> HealthCheckResponse:
    """
    Health check endpoint for monitoring and load balancers.

    Returns basic information about the deployment status.
    """
    return HealthCheckResponse(
        status="healthy",
        model=defaults.base.name,
        version=__version__,
    )


@app.function(timeout=defaults.container.health_check_timeout)
@modal.web_endpoint(method="GET", label="info")
def model_info() -> ModelInfoResponse:
    """
    Get model configuration and deployment information.

    Useful for clients to discover model capabilities and limits.
    """
    return ModelInfoResponse(
        model_name=defaults.base.name,
        max_tokens=defaults.sampling.max_tokens,
        max_model_len=defaults.engine.max_model_len,
        gpu_type=defaults.gpu.gpu_type,
        gpu_count=(
            defaults.gpu.gpu_count
            if defaults.gpu.gpu_count
            else defaults.engine.tensor_parallel_size
        ),
        tensor_parallel_size=defaults.engine.tensor_parallel_size,
        temperature=defaults.sampling.temperature,
        enable_prefix_caching=defaults.engine.enable_prefix_caching,
    )


# ============================================================================
# GENERATION ENDPOINTS
# ============================================================================


@app.function(
    timeout=defaults.container.timeout,
    min_containers=defaults.container.min_containers,
)
@modal.fastapi_endpoint(method="POST", label="generate")
async def generate(request: GenerateRequest) -> GenerateResponse:
    """
    Generate text from a prompt or conversation.

    This endpoint supports both chat-style messages and raw prompts.
    Parameters can be overridden per-request or use configured defaults.

    Example with messages:
    ```json
    {
      "messages": [
        {"role": "user", "content": "What is the capital of France?"}
      ],
      "temperature": 0.7,
      "max_tokens": 100
    }
    ```

    Example with raw prompt:
    ```json
    {
      "prompt": "Once upon a time",
      "temperature": 0.9,
      "max_tokens": 200
    }
    ```
    """
    try:
        inference = Inference()
        return await inference.generate.remote.aio(request)
    except Exception as e:
        logger.error(f"Error in generate endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.function(
    timeout=defaults.container.timeout,
    min_containers=defaults.container.min_containers,
)
@modal.fastapi_endpoint(method="POST", label="generate-stream")
async def generate_stream(request: GenerateRequest):
    """
    Generate text with streaming response.

    Returns text chunks as they are generated in Server-Sent Events format.
    Useful for progressive display in user interfaces.

    The stream ends with a "data: [DONE]" message.
    """
    try:
        inference = Inference()

        async def stream_generator():
            async for chunk in inference.generate_stream.remote_gen.aio(request):
                yield f"data: {json.dumps({'text': chunk})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    except Exception as e:
        logger.error(f"Error in generate_stream endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.function(
    timeout=defaults.container.timeout,
    min_containers=defaults.container.min_containers,
)
@modal.concurrent(max_inputs=defaults.container.api_max_inputs)
@modal.fastapi_endpoint(method="POST", label="generate-batch")
async def generate_batch(request: BatchGenerateRequest) -> BatchGenerateResponse:
    """
    Generate text for multiple requests in parallel.

    Efficiently processes multiple prompts concurrently,
    improving throughput for batch workloads.

    Example:
    ```json
    {
      "requests": [
        {"messages": [{"role": "user", "content": "What is 2+2?"}]},
        {"messages": [{"role": "user", "content": "What is the capital of Japan?"}]},
        {"prompt": "Complete this: The sky is"}
      ]
    }
    ```
    """
    try:
        inference = Inference()
        responses = await inference.generate_batch.remote.aio(request.requests)
        return BatchGenerateResponse(responses=responses)
    except Exception as e:
        logger.error(f"Error in generate_batch endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# CLI COMMANDS (for local testing)
# ============================================================================


@app.local_entrypoint()
def main():
    """
    Test the inference locally.

    Run with: modal run src/vllm_forge/api.py
    """
    print(f"Testing {defaults.base.name}...")
    print(f"GPU: {defaults.gpu.gpu_config}")
    print(f"Max tokens: {defaults.sampling.max_tokens}")
    print(f"Max model length: {defaults.engine.max_model_len}\n")

    # Test single generation
    request = GenerateRequest(
        messages=[Message(role="user", content="What is the capital of France?")],
        max_tokens=100,
    )

    inference = Inference()
    result = inference.generate.remote(request)

    print(f"📝 Generated text:\n{result.text}")
    print(f"\n📊 Tokens: {result.tokens}, Prompt tokens: {result.prompt_tokens}")
    print("\n✅ Test completed successfully!")
