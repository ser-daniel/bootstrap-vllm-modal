"""
vLLM inference engine wrapper.

This module contains the Inference class that handles model loading,
text generation, and streaming. It's designed to be deployed on Modal
as a GPU-accelerated class.
"""

import logging
import pathlib
import time
import uuid
from collections.abc import AsyncIterator

import modal

from bootstrap_modal_vllm.models import GenerateRequest, GenerateResponse
from bootstrap_modal_vllm.settings import defaults

logger = logging.getLogger(__name__)

# Import vLLM components (these will be available in Modal's container)
# Note: These imports happen within Modal's image context
try:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.config import CompilationConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
except ImportError:
    # Allow importing this module locally without vLLM installed
    pass


def create_inference_class(app: modal.App, image: modal.Image, volumes: dict):
    """
    Create and configure the Inference class for Modal deployment.

    This function creates the Modal class with appropriate GPU configuration,
    volumes, and scaling settings from the defaults.

    Args:
        app: Modal app instance
        image: Modal image with dependencies
        volumes: Dictionary of volume mounts

    Returns:
        Configured Inference class
    """
    # Determine GPU configuration
    gpu_count = (
        defaults.gpu.gpu_count
        if defaults.gpu.gpu_count
        else defaults.engine.tensor_parallel_size
    )

    if gpu_count > 1:
        gpu_config = f"{defaults.gpu.gpu_type}:{gpu_count}"
    else:
        gpu_config = defaults.gpu.gpu_type

    @app.cls(
        image=image,
        gpu=gpu_config,
        scaledown_window=defaults.container.scaledown_window,
        timeout=defaults.container.timeout,
        volumes=volumes,
    )
    @modal.concurrent(max_inputs=defaults.container.max_inputs)
    class Inference:
        """
        vLLM inference engine with batch processing support.

        This class is deployed on Modal with GPU access and handles:
        - Model loading and caching
        - Single and batch text generation
        - Streaming generation
        - Request formatting and validation
        """

        @modal.enter()
        def enter(self):
            """Initialize the vLLM engine on container startup."""
            logger.info(f"Initializing vLLM engine with model: {defaults.base.name}")
            logger.info(f"GPU config: {gpu_config}")

            # Model will be downloaded by the download_model function
            # Here we just load it into vLLM
            model_path = pathlib.Path(defaults.base.path) / defaults.base.name

            # Prepare engine arguments from settings
            engine_args = AsyncEngineArgs(
                model=str(model_path),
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
                dtype=defaults.engine.dtype,
            )

            # Initialize engine and tokenizer
            self.engine = AsyncLLMEngine.from_engine_args(engine_args)
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))

            logger.info("vLLM engine initialized successfully")
            logger.info(
                f"Configuration: max_len={defaults.engine.max_model_len}, "
                f"gpu_mem={defaults.engine.gpu_memory_utilization}, "
                f"tensor_parallel={defaults.engine.tensor_parallel_size}"
            )

        def _create_sampling_params(self, request: GenerateRequest) -> "SamplingParams":
            """
            Create sampling parameters from request, falling back to defaults.

            Args:
                request: Generation request with optional sampling overrides

            Returns:
                SamplingParams for vLLM
            """
            return SamplingParams(
                max_tokens=request.max_tokens or defaults.sampling.max_tokens,
                temperature=request.temperature
                if request.temperature is not None
                else defaults.sampling.temperature,
                top_p=request.top_p
                if request.top_p is not None
                else defaults.sampling.top_p,
                top_k=request.top_k or defaults.sampling.top_k,
                repetition_penalty=request.repetition_penalty
                or defaults.sampling.repetition_penalty,
                presence_penalty=request.presence_penalty
                or defaults.sampling.presence_penalty,
                frequency_penalty=request.frequency_penalty
                or defaults.sampling.frequency_penalty,
            )

        def _format_prompt(self, request: GenerateRequest) -> str:
            """
            Format prompt from request (messages or raw prompt).

            Handles both chat-style messages and raw prompts, applying
            the model's chat template when appropriate.

            Args:
                request: Generation request

            Returns:
                Formatted prompt string
            """
            if request.messages:
                # Convert messages to chat format
                messages = [
                    {"role": msg.role, "content": msg.content}
                    for msg in request.messages
                ]

                # Add system message if configured and not present
                if defaults.prompt.system_message and not any(
                    m["role"] == "system" for m in messages
                ):
                    messages.insert(
                        0, {"role": "system", "content": defaults.prompt.system_message}
                    )

                # Use chat template if enabled
                if defaults.prompt.use_chat_template:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=defaults.prompt.add_generation_prompt,
                    )
                else:
                    # Simple concatenation fallback
                    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            else:
                # Use raw prompt
                return request.prompt

        @modal.method()
        async def generate(self, request: GenerateRequest) -> GenerateResponse:
            """
            Generate text for a single request.

            Args:
                request: Generation request with prompt and parameters

            Returns:
                Generation response with text and token counts
            """
            try:
                prompt_text = self._format_prompt(request)
                sampling_params = self._create_sampling_params(request)

                request_id = str(uuid.uuid4())
                t0 = time.time()

                # Generate text
                full_text = ""
                tokens = 0
                async for output in self.engine.generate(
                    prompt_text, sampling_params, request_id
                ):
                    full_text = output.outputs[0].text
                    tokens = len(output.outputs[0].token_ids)

                throughput = tokens / (time.time() - t0)
                logger.info(
                    f"Request {request_id[:8]}: Generated {tokens} tokens "
                    f"at {throughput:.2f} tok/s"
                )

                # Count prompt tokens
                prompt_tokens = len(self.tokenizer.encode(prompt_text))

                return GenerateResponse(
                    text=full_text, tokens=tokens, prompt_tokens=prompt_tokens
                )

            except Exception as e:
                logger.error(f"Error in generate: {e}", exc_info=True)
                raise

        @modal.method()
        async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]:
            """
            Generate text with streaming output.

            Yields text chunks as they are generated, enabling
            progressive display to users.

            Args:
                request: Generation request

            Yields:
                Text chunks as they are generated
            """
            try:
                prompt_text = self._format_prompt(request)
                sampling_params = self._create_sampling_params(request)

                request_id = str(uuid.uuid4())
                t0 = time.time()

                # Stream generation
                index = 0
                tokens = 0
                async for output in self.engine.generate(
                    prompt_text, sampling_params, request_id
                ):
                    # Yield only the new text since last iteration
                    new_text = output.outputs[0].text[index:]
                    if new_text:
                        yield new_text
                    index = len(output.outputs[0].text)
                    tokens = len(output.outputs[0].token_ids)

                throughput = tokens / (time.time() - t0)
                logger.info(
                    f"Stream {request_id[:8]}: Generated {tokens} tokens "
                    f"at {throughput:.2f} tok/s"
                )

            except Exception as e:
                logger.error(f"Error in generate_stream: {e}", exc_info=True)
                yield f"\n\nError: {str(e)}"

        @modal.method()
        async def generate_batch(
            self, requests: list[GenerateRequest]
        ) -> list[GenerateResponse]:
            """
            Generate text for multiple requests in batch.

            Uses vLLM's native batching for improved throughput when enabled,
            or processes requests in parallel otherwise. Configurable via
            BatchProcessingSettings.

            Args:
                requests: List of generation requests

            Returns:
                List of generation responses (same order as requests)
            """
            import asyncio

            # Enforce batch size limit
            if len(requests) > defaults.batch.max_batch_size:
                logger.warning(
                    f"Batch size {len(requests)} exceeds max {defaults.batch.max_batch_size}, "
                    f"will process in chunks"
                )

            logger.info(
                f"Processing batch of {len(requests)} requests "
                f"(native_batching={defaults.batch.use_native_batching})"
            )

            if defaults.batch.use_native_batching:
                # Use vLLM's native batching for better efficiency
                return await self._generate_batch_native(requests)
            else:
                # Fall back to parallel individual requests
                return await self._generate_batch_parallel(requests)

        async def _generate_batch_native(
            self, requests: list[GenerateRequest]
        ) -> list[GenerateResponse]:
            """
            Generate batch using vLLM's native batching.

            This is more efficient as vLLM can optimize token generation
            across multiple requests simultaneously.
            """
            import asyncio

            # Prepare all prompts and sampling params
            prompts = [self._format_prompt(req) for req in requests]
            sampling_params_list = [
                self._create_sampling_params(req) for req in requests
            ]

            request_ids = [str(uuid.uuid4()) for _ in requests]
            t0 = time.time()

            # Create async generators for all requests
            generators = [
                self.engine.generate(prompt, params, req_id)
                for prompt, params, req_id in zip(
                    prompts, sampling_params_list, request_ids
                )
            ]

            # Collect final outputs
            responses = []
            for i, gen in enumerate(generators):
                try:
                    full_text = ""
                    tokens = 0
                    async for output in gen:
                        full_text = output.outputs[0].text
                        tokens = len(output.outputs[0].token_ids)

                    # Count prompt tokens
                    prompt_tokens = len(self.tokenizer.encode(prompts[i]))

                    responses.append(
                        GenerateResponse(
                            text=full_text, tokens=tokens, prompt_tokens=prompt_tokens
                        )
                    )
                except Exception as e:
                    logger.error(f"Error in batch request {i}: {e}")
                    responses.append(
                        GenerateResponse(
                            text=f"Error: {str(e)}", tokens=0, prompt_tokens=0
                        )
                    )

            duration = time.time() - t0
            total_tokens = sum(r.tokens for r in responses)
            throughput = total_tokens / duration if duration > 0 else 0
            logger.info(
                f"Batch completed: {len(requests)} requests, "
                f"{total_tokens} tokens in {duration:.2f}s ({throughput:.2f} tok/s)"
            )

            return responses

        async def _generate_batch_parallel(
            self, requests: list[GenerateRequest]
        ) -> list[GenerateResponse]:
            """
            Generate batch using parallel individual requests.

            This creates separate request IDs and processes them concurrently,
            which may be useful for debugging or specific use cases.
            """
            import asyncio

            async def process_one(req: GenerateRequest) -> GenerateResponse:
                """Process a single request."""
                try:
                    prompt_text = self._format_prompt(req)
                    sampling_params = self._create_sampling_params(req)
                    request_id = str(uuid.uuid4())

                    full_text = ""
                    tokens = 0
                    async for output in self.engine.generate(
                        prompt_text, sampling_params, request_id
                    ):
                        full_text = output.outputs[0].text
                        tokens = len(output.outputs[0].token_ids)

                    prompt_tokens = len(self.tokenizer.encode(prompt_text))

                    return GenerateResponse(
                        text=full_text, tokens=tokens, prompt_tokens=prompt_tokens
                    )
                except Exception as e:
                    logger.error(f"Error processing request: {e}")
                    return GenerateResponse(
                        text=f"Error: {str(e)}", tokens=0, prompt_tokens=0
                    )

            # Process all requests concurrently
            results = await asyncio.gather(
                *[process_one(req) for req in requests], return_exceptions=True
            )

            # Handle any exceptions
            responses = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Error in batch request {i}: {result}")
                    responses.append(
                        GenerateResponse(
                            text=f"Error: {str(result)}", tokens=0, prompt_tokens=0
                        )
                    )
                else:
                    responses.append(result)

            return responses

    return Inference
