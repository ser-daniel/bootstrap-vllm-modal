import json
import pathlib
import re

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
    import re
    import time
    import uuid
    from collections.abc import AsyncIterator

    from bs4 import BeautifulSoup, NavigableString, Tag  # type: ignore  # noqa: F401
    from transformers import AutoTokenizer
    from vllm import SamplingParams  # type: ignore
    from vllm.config import CompilationConfig  # type: ignore
    from vllm.engine.arg_utils import AsyncEngineArgs  # type: ignore
    from vllm.engine.async_llm_engine import AsyncLLMEngine  # type: ignore


def recommended_readerlm_processing(html_content: str) -> str:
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


@app.function(timeout=60 * 60, image=image, volumes={"/vol/model": model_cache})
def download_reader_model() -> None:
    """Download and cache the ReaderLM model in the container image."""
    from huggingface_hub import snapshot_download

    # Check if model is already downloaded
    model_path = pathlib.Path(defaults.base.path)
    if model_path.exists() and any(model_path.iterdir()):
        print(f"Model already exists at {model_path}, skipping download")
        return

    # Handle revision being None
    download_kwargs = {
        "repo_id": defaults.base.name,
        "local_dir": f"{defaults.base.path}/{defaults.base.name}",
        "revision": defaults.base.revision,
    }
    print(f"Downloading model {defaults.base.name} to {defaults.base.path}")
    snapshot_download(**download_kwargs)
    print("Model download completed")


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.cls(
    image=image,
    gpu=f"A100:{defaults.engine.tensor_parallel_size}",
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
            model=defaults.base.name,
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
        """Generate text for a single prompt."""
        request_id = str(uuid.uuid4())
        tokenizer = AutoTokenizer.from_pretrained(defaults.base.name)
        prompt_text = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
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

    @modal.method()
    async def generate_batch(
        self, prompts: list[list[dict]]
    ) -> AsyncIterator[tuple[int, str]]:
        """Generate text for multiple prompts concurrently, yielding (prompt_index, full_text) tuples."""
        import asyncio

        async def process_single_prompt(
            prompt_idx: int, prompt: list[dict]
        ) -> tuple[int, str]:
            """Process a single prompt and return the complete result."""
            chunks = []
            async for chunk in self.generate.remote_gen.aio(prompt):
                chunks.append(chunk)
            return prompt_idx, "".join(chunks)

        # Create tasks for all prompts
        tasks = [
            asyncio.create_task(process_single_prompt(i, prompt))
            for i, prompt in enumerate(prompts)
        ]

        # Yield results as they complete
        for completed_task in asyncio.as_completed(tasks):
            try:
                prompt_idx, full_text = await completed_task
                yield (prompt_idx, full_text)
            except Exception as e:
                logger.error(f"Error in batch processing: {e}")
                # We don't know which prompt failed, so we'll handle this in the caller


@app.function(timeout=60 * 60)
@modal.concurrent(max_inputs=12)
async def result_stream(html_chunks: list[dict]):
    """Stream results for HTML chunks with automatic semantic chunking."""
    try:
        import html

        reader = Inference()

        # Process each original chunk and apply semantic chunking if needed
        processed_chunks = []
        for original_idx, chunk_data in enumerate(html_chunks):
            html_content = html.unescape(chunk_data.get("chunk", ""))
            html_content = recommended_readerlm_processing(html_content)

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

        # Process chunks in batches of 10
        batch_size = 10
        for batch_start in range(0, len(processed_chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(processed_chunks))
            batch_chunks = processed_chunks[batch_start:batch_end]

            # Extract prompts for batch processing
            batch_prompts = [chunk_info["prompt"] for chunk_info in batch_chunks]

            # Track which chunks have been processed
            completed_chunks = set()

            try:
                # Process batch and yield results as they complete
                async for prompt_idx, output in reader.generate_batch.remote_gen.aio(
                    batch_prompts
                ):
                    if prompt_idx < len(batch_chunks):
                        chunk_info = batch_chunks[prompt_idx]
                        global_index = batch_start + prompt_idx
                        completed_chunks.add(prompt_idx)

                        result_obj = {
                            "index": global_index,
                            "original_index": chunk_info["original_index"],
                            "sub_index": chunk_info["sub_index"],
                            "total_sub_chunks": chunk_info["total_sub_chunks"],
                            "output": output,
                        }
                        yield f"data: {json.dumps(result_obj)}\n\n".encode("utf-8")

                # Handle any chunks that didn't complete due to errors
                for i, chunk_info in enumerate(batch_chunks):
                    if i not in completed_chunks:
                        global_index = batch_start + i
                        result_obj = {
                            "index": global_index,
                            "original_index": chunk_info["original_index"],
                            "sub_index": chunk_info["sub_index"],
                            "total_sub_chunks": chunk_info["total_sub_chunks"],
                            "output": "Error: Processing failed",
                        }
                        yield f"data: {json.dumps(result_obj)}\n\n".encode("utf-8")

            except Exception as e:
                logger.error(f"Error generating batch {batch_start}-{batch_end}: {e}")
                # Yield error results for any unprocessed chunks in this batch
                for i, chunk_info in enumerate(batch_chunks):
                    if i not in completed_chunks:
                        global_index = batch_start + i
                        result_obj = {
                            "index": global_index,
                            "original_index": chunk_info["original_index"],
                            "sub_index": chunk_info["sub_index"],
                            "total_sub_chunks": chunk_info["total_sub_chunks"],
                            "output": f"Error: {str(e)}",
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
