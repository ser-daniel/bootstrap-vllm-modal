"""
Bootstrap Modal vLLM API

This is the main entry point for deploying vLLM inference on Modal.
It provides REST API endpoints for text generation with any HuggingFace model.

Key Features:
- Single and batch generation
- Streaming support
- Configurable via environment variables
- Auto-scaling with Modal

Usage:
    modal deploy src/bootstrap_modal_vllm/api.py

    # With custom model:
    MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3 modal deploy src/bootstrap_modal_vllm/api.py
"""

import json
import logging
import os
import pathlib
import re

import modal
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from bootstrap_modal_vllm import __version__
from bootstrap_modal_vllm.image import image, model_cache, volumes
from bootstrap_modal_vllm.inference import create_inference_class
from bootstrap_modal_vllm.models import (
    BatchGenerateRequest,
    BatchGenerateResponse,
    GenerateRequest,
    GenerateResponse,
    HealthCheckResponse,
    HtmlChunk,
    HtmlToTextRequest,
    Message,
    ModelInfoResponse,
)
from bootstrap_modal_vllm.settings import defaults

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Modal app
app = modal.App(
    "bootstrap-modal-vllm",
    image=image,
)

# Import vLLM components within image context (needed for download function)
with image.imports():
    import time
    import uuid
    from collections.abc import AsyncIterator

    from bs4 import BeautifulSoup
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
# OPTIONAL: HTML TO TEXT ENDPOINT
# ============================================================================
# This is an example specialized endpoint. Remove if not needed.


def recommended_html_processing(html_content: str) -> str:
    """
    Clean HTML for processing (optional utility).

    Removes scripts, styles, and other non-content elements to reduce
    token usage and improve output quality.
    """
    SCRIPT_PATTERN = r"<[ ]*script.*?\/[ ]*script[ ]*>"
    STYLE_PATTERN = r"<[ ]*style.*?\/[ ]*style[ ]*>"
    META_PATTERN = r"<[ ]*meta.*?>"
    COMMENT_PATTERN = r"<[ ]*!--.*?--[ ]*>"
    LINK_PATTERN = r"<[ ]*link.*?>"
    BASE64_IMG_PATTERN = r'<img[^>]+src="data:image/[^;]+;base64,[^"]+"[^>]*>'
    SVG_PATTERN = r"(<svg[^>]*>)(.*?)(<\/svg>)"

    html_content = re.sub(
        SCRIPT_PATTERN, "", html_content, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )
    html_content = re.sub(
        STYLE_PATTERN, "", html_content, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )
    html_content = re.sub(
        META_PATTERN, "", html_content, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )
    html_content = re.sub(
        COMMENT_PATTERN,
        "",
        html_content,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    html_content = re.sub(
        LINK_PATTERN, "", html_content, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )
    html_content = re.sub(
        SVG_PATTERN,
        lambda match: f"{match.group(1)}<svg></svg>{match.group(3)}",
        html_content,
        flags=re.DOTALL,
    )
    return re.sub(BASE64_IMG_PATTERN, '<img src="#"/>', html_content, flags=re.DOTALL)


# Only enable HTML endpoint if explicitly requested
ENABLE_HTML_ENDPOINT = os.getenv("ENABLE_HTML_ENDPOINT", "false").lower() == "true"

if ENABLE_HTML_ENDPOINT:

    @app.function(timeout=defaults.container.timeout, min_containers=0)
    @modal.concurrent(max_inputs=defaults.container.api_max_inputs)
    @modal.fastapi_endpoint(method="POST", label="html-to-text")
    async def html_to_text(request: HtmlToTextRequest):
        """
        Convert HTML to text/markdown (example endpoint for document processing).

        This is an optional example showing how to use this template for
        specialized tasks like HTML processing. Can be removed if not needed.

        Example:
        ```json
        {
          "chunks": [
            {"html": "<h1>Title</h1><p>Paragraph</p>"}
          ]
        }
        ```
        """
        try:
            from bootstrap_modal_vllm.chunking import semantic_html_chunker

            inference = Inference()
            results = []

            for chunk_data in request.chunks:
                # Clean HTML
                html_content = recommended_html_processing(chunk_data.html)

                # Optionally chunk if enabled
                if defaults.chunking.enabled:
                    sub_chunks = semantic_html_chunker(html_content)
                else:
                    sub_chunks = [html_content]

                # Process each chunk
                for sub_chunk in sub_chunks:
                    # Create prompt for HTML to markdown conversion
                    gen_request = GenerateRequest(
                        messages=[
                            Message(
                                role="user",
                                content=f"Extract the main content from the given HTML and convert it to Markdown format.\n```html\n{sub_chunk}\n```",
                            )
                        ]
                    )

                    response = await inference.generate.remote.aio(gen_request)
                    results.append({"html": sub_chunk, "markdown": response.text})

            return {"results": results}

        except Exception as e:
            logger.error(f"Error in html_to_text endpoint: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# CLI COMMANDS (for local testing)
# ============================================================================


@app.local_entrypoint()
def main():
    """
    Test the inference locally.

    Run with: modal run src/bootstrap_modal_vllm/api.py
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
