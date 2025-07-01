import html
import json
import pathlib

import modal
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from solo_reader_lm.chunking import semantic_html_chunker
from solo_reader_lm.prompt import create_prompt
from solo_reader_lm.settings import defaults

image = (
    modal.Image.debian_slim()
    .pip_install(
        "fastapi[standard]",
        "transformers",
        "vllm==0.9.1",
        "mistral_common",  # Required for Mistral models
        "huggingface_hub[hf_transfer]==0.32.0",
        "flashinfer-python==0.2.6.post1",
        "beautifulsoup4",
        "lxml",
        "aiohttp",  # For HTTP requests to vLLM server
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HUB_CACHE": defaults.base.path,
            "VLLM_USE_V1": "1",
        }
    )
    .add_local_python_source("solo_reader_lm")
)

model_cache = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)
app = modal.App(
    "solo-reader-lm",
    image=image,
)

with image.imports():
    import logging
    import time
    import uuid
    from collections.abc import AsyncIterator

    from bs4 import BeautifulSoup, NavigableString, Tag  # type: ignore  # noqa: F401
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from vllm import SamplingParams  # type: ignore
    from vllm.config import CompilationConfig  # type: ignore
    from vllm.engine.arg_utils import AsyncEngineArgs  # type: ignore
    from vllm.engine.async_llm_engine import AsyncLLMEngine  # type: ignore


@app.function(timeout=60 * 60)
def download_reader_model() -> None:
    """Download and cache the Mistral model in the container image."""
    from huggingface_hub import snapshot_download

    # Check if model is already downloaded
    model_path = pathlib.Path(defaults.base.path)
    if model_path.exists() and any(model_path.iterdir()):
        print(f"Model already exists at {model_path}, skipping download")
        return

    # Handle revision being None
    download_kwargs = {
        "repo_id": defaults.base.name,
        "ignore_patterns": [
            "*.pt",
            "*.bin",
        ],  # Only ignore old format weights, keep all config files
        "local_dir": defaults.base.path,
        "local_dir_use_symlinks": False,  # Ensure files are copied, not symlinked
    }

    if defaults.base.revision:
        download_kwargs["revision"] = defaults.base.revision

    print(f"Downloading model {defaults.base.name} to {defaults.base.path}")
    snapshot_download(**download_kwargs)
    print("Model download completed")


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def format_messages_for_mistral(messages: list[dict]) -> str:
    """Convert chat messages to Mistral format and encode them properly."""

    # Convert dict messages to mistral_common message objects
    mistral_messages = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "system":
            mistral_messages.append(SystemMessage(content=content))
        elif role == "user":
            mistral_messages.append(UserMessage(content=content))
        elif role == "assistant":
            mistral_messages.append(AssistantMessage(content=content))

    # Create ChatCompletionRequest
    completion_request = ChatCompletionRequest(messages=mistral_messages)

    # For vLLM, we need to format this as a string prompt
    # Let's manually format it since we don't have direct access to the tokenizer here
    formatted_parts = []

    for msg in mistral_messages:
        if isinstance(msg, SystemMessage):
            formatted_parts.append(f"<s>[INST] {msg.content} [/INST]")
        elif isinstance(msg, UserMessage):
            if formatted_parts:
                formatted_parts.append(f"[INST] {msg.content} [/INST]")
            else:
                formatted_parts.append(f"<s>[INST] {msg.content} [/INST]")
        elif isinstance(msg, AssistantMessage):
            formatted_parts.append(f" {msg.content}</s>")

    # If the last message is a user message, we need to add a space for the assistant to respond
    if mistral_messages and isinstance(mistral_messages[-1], UserMessage):
        formatted_parts.append(" ")

    return "".join(formatted_parts)


@app.cls(
    image=image,
    gpu=f"H100:{defaults.engine.tensor_parallel_size}",
    scaledown_window=5 * 60,
    timeout=60 * 60,
    volumes={
        "/vol/model": model_cache,  # Mount model cache to the model directory
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=512)
class Inference:
    @modal.enter()
    def enter(self):
        # Download model if not exists
        download_reader_model.remote()

        # Initialize AsyncLLMEngine with Mistral-specific parameters
        engine_args = AsyncEngineArgs(
            model=defaults.base.path,
            tokenizer_mode="mistral",
            config_format="mistral",
            load_format="mistral",
            compilation_config=defaults.engine.compilation_params.as_vllm_config(
                CompilationConfig
            ),
            gpu_memory_utilization=defaults.engine.gpu_memory_utilization,
            tensor_parallel_size=defaults.engine.tensor_parallel_size,
            enforce_eager=defaults.engine.enforce_eager,
            max_model_len=defaults.engine.max_model_len,
            enable_prefix_caching=defaults.engine.enable_prefix_caching,
            trust_remote_code=defaults.engine.trust_remote_code,
            disable_custom_all_reduce=defaults.engine.disable_custom_all_reduce,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.sampling_params = SamplingParams(
            max_tokens=defaults.sampling.max_tokens,
            temperature=defaults.sampling.temperature,
            top_p=defaults.sampling.top_p,
            repetition_penalty=defaults.sampling.repetition_penalty,
            presence_penalty=defaults.sampling.presence_penalty,
            frequency_penalty=defaults.sampling.frequency_penalty,
        )

    @modal.method()
    async def generate(self, prompt: list[dict]) -> AsyncIterator[str]:
        # Format messages for Mistral
        prompt_text = format_messages_for_mistral(prompt)

        request_id = str(uuid.uuid4())
        results_generator = self.engine.generate(
            prompt_text,
            self.sampling_params,
            request_id,
        )

        t0 = time.time()
        index, tokens = 0, 0
        async for request_output in results_generator:
            yield request_output.outputs[0].text[index:]
            index = len(request_output.outputs[0].text)
            tokens = len(request_output.outputs[0].token_ids)

        throughput = tokens / (time.time() - t0)
        print(f"🧠: Effective throughput of {throughput:.2f} tok/s")


@app.function(timeout=60 * 60)
@modal.concurrent(max_inputs=12)
async def result_stream(html_chunks: list[dict]):
    """Stream results for HTML chunks with automatic semantic chunking."""
    try:
        reader = Inference()

        # Process each original chunk and apply semantic chunking if needed
        processed_chunks = []
        for original_idx, chunk_data in enumerate(html_chunks):
            html_content = html.unescape(chunk_data.get("chunk", ""))

            # Apply semantic chunking
            sub_chunks = semantic_html_chunker(html_content)

            # Create sub-chunk entries with tracking info
            for sub_idx, sub_chunk in enumerate(sub_chunks):
                processed_chunks.append(
                    {
                        "original_index": original_idx,
                        "sub_index": sub_idx,
                        "total_sub_chunks": len(sub_chunks),
                        "chunk": sub_chunk,
                        "prompt": create_prompt(sub_chunk),
                    }
                )

        logger.info(
            f"Processing {len(html_chunks)} original chunks split into {len(processed_chunks)} sub-chunks"
        )

        # Process all sub-chunks and stream results
        for i, chunk_info in enumerate(processed_chunks):
            try:
                # Collect all chunks from the streaming generator
                chunks = []
                async for chunk in reader.generate.remote_gen.aio(chunk_info["prompt"]):
                    chunks.append(chunk)

                output = "".join(chunks)

            except Exception as e:
                logger.error(f"Error generating text for chunk {i}: {e}")
                output = f"Error: {str(e)}"

            # Stream result with metadata for proper reassembly
            result_obj = {
                "index": i,
                "original_index": chunk_info["original_index"],
                "sub_index": chunk_info["sub_index"],
                "total_sub_chunks": chunk_info["total_sub_chunks"],
                "output": output,
            }
            yield f"data: {json.dumps(result_obj)}\n\n".encode("utf-8")

        # Send end marker
        yield "data: [DONE]\n\n".encode("utf-8")

    except Exception as e:
        logger.error(f"Error in result_stream: {e}")
        yield f"data: Error: {str(e)}\n\n".encode("utf-8")


class HtmlToTextRequest(BaseModel):
    chunks: list[dict[str, str]]


@app.function(min_containers=1, timeout=60 * 60)
@modal.fastapi_endpoint(method="POST", label="html-to-text")
async def html_to_text_stream(data: HtmlToTextRequest):
    return StreamingResponse(
        result_stream.remote_gen(data.chunks),
        media_type="text/event-stream",
    )
