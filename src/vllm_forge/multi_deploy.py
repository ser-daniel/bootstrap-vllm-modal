"""
Multi-model deployment generator for Modal.

This module provides functions to generate and deploy multiple models
from a deployment specification file. It creates separate Modal inference
classes and endpoints for each model defined in the spec.
"""

import logging
import pathlib
from typing import Any

import modal

from vllm_forge.image import create_vllm_image, create_volumes
from vllm_forge.model_spec import DeploymentSpec, ModelSpec
from vllm_forge.models import GenerateRequest, GenerateResponse

logger = logging.getLogger(__name__)

# Global registries used by the API gateway to avoid capturing Modal objects
GLOBAL_DEPLOYMENT_SPEC: DeploymentSpec | None = None
GLOBAL_MODEL_CLASSES: dict[str, Any] = {}


class MultiModelDeployment:
    """
    Multi-model deployment manager.

    Handles creating Modal apps with multiple model deployments,
    each with their own GPU configuration, endpoints, and settings.
    """

    def __init__(self, spec: DeploymentSpec):
        """
        Initialize multi-model deployment from spec.

        Args:
            spec: Deployment specification
        """
        self.spec = spec
        self.app = modal.App(spec.deployment.name)
        self.image = create_vllm_image()
        self.volumes = create_volumes()
        self.inference_classes: dict[str, Any] = {}
        self._api_registered = False

    def create_inference_class_for_model(self, model_spec: ModelSpec) -> Any:
        """
        Create a Modal inference class for a specific model.

        Args:
            model_spec: Model specification

        Returns:
            Configured Modal Inference class
        """
        # Import vLLM components within image context
        with self.image.imports():
            from transformers import AutoTokenizer
            from vllm import SamplingParams
            from vllm.config import CompilationConfig
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine

        sanitized_name = model_spec.name.replace("-", "_")

        class Inference:
            """vLLM inference engine for a specific model."""

            model_name = model_spec.name
            model_id = model_spec.model_id

            @modal.enter()
            def enter(self):
                """Initialize the vLLM engine."""
                logger.info(f"Initializing vLLM for model: {self.model_id}")

                model_path = pathlib.Path("/vol/model") / self.model_id

                # Prepare engine arguments
                engine_args = AsyncEngineArgs(
                    model=str(model_path),
                    compilation_config=CompilationConfig(
                        level=model_spec.vllm.compilation_level,
                        use_cudagraph=model_spec.vllm.use_cudagraph,
                    ),
                    gpu_memory_utilization=model_spec.vllm.gpu_memory_utilization,
                    tensor_parallel_size=model_spec.gpu.count,  # Match GPU count
                    enforce_eager=model_spec.vllm.enforce_eager,
                    max_model_len=model_spec.vllm.max_model_len,
                    enable_prefix_caching=model_spec.vllm.enable_prefix_caching,
                    trust_remote_code=model_spec.vllm.trust_remote_code,
                    dtype=model_spec.vllm.dtype.value,
                )

                self.engine = AsyncLLMEngine.from_engine_args(engine_args)
                self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
                self.model_spec = model_spec

                logger.info(f"✓ Model {self.model_id} initialized")

            def _create_sampling_params(
                self, request: GenerateRequest
            ) -> "SamplingParams":
                """Create sampling parameters from request."""
                return SamplingParams(
                    max_tokens=request.max_tokens
                    or self.model_spec.sampling.max_tokens,
                    temperature=(
                        request.temperature
                        if request.temperature is not None
                        else self.model_spec.sampling.temperature
                    ),
                    top_p=(
                        request.top_p
                        if request.top_p is not None
                        else self.model_spec.sampling.top_p
                    ),
                    top_k=request.top_k or self.model_spec.sampling.top_k,
                    repetition_penalty=request.repetition_penalty
                    or self.model_spec.sampling.repetition_penalty,
                    presence_penalty=request.presence_penalty or 0.0,
                    frequency_penalty=request.frequency_penalty or 0.0,
                )

            def _format_prompt(self, request: GenerateRequest) -> str:
                """Format prompt from request."""
                if request.messages:
                    messages = [
                        {"role": msg.role, "content": msg.content}
                        for msg in request.messages
                    ]

                    # Add system message if configured
                    if self.model_spec.system_message and not any(
                        m["role"] == "system" for m in messages
                    ):
                        messages.insert(
                            0,
                            {
                                "role": "system",
                                "content": self.model_spec.system_message,
                            },
                        )

                    return self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    return request.prompt

            @modal.method()
            async def generate(self, request: GenerateRequest) -> GenerateResponse:
                """Generate text for a single request."""
                import time
                import uuid

                try:
                    prompt_text = self._format_prompt(request)
                    sampling_params = self._create_sampling_params(request)

                    request_id = str(uuid.uuid4())
                    t0 = time.time()

                    full_text = ""
                    tokens = 0
                    async for output in self.engine.generate(
                        prompt_text, sampling_params, request_id
                    ):
                        full_text = output.outputs[0].text
                        tokens = len(output.outputs[0].token_ids)

                    throughput = tokens / (time.time() - t0)
                    logger.info(
                        f"{self.model_name}: {tokens} tokens at {throughput:.2f} tok/s"
                    )

                    prompt_tokens = len(self.tokenizer.encode(prompt_text))

                    return GenerateResponse(
                        text=full_text, tokens=tokens, prompt_tokens=prompt_tokens
                    )

                except Exception as e:
                    logger.error(f"Error in {self.model_name}.generate: {e}")
                    raise

            @modal.method()
            async def generate_stream(self, request: GenerateRequest):
                """Generate text with streaming output."""
                import time
                import uuid
                from collections.abc import AsyncIterator

                try:
                    prompt_text = self._format_prompt(request)
                    sampling_params = self._create_sampling_params(request)

                    request_id = str(uuid.uuid4())

                    index = 0
                    async for output in self.engine.generate(
                        prompt_text, sampling_params, request_id
                    ):
                        new_text = output.outputs[0].text[index:]
                        if new_text:
                            yield new_text
                        index = len(output.outputs[0].text)

                except Exception as e:
                    logger.error(f"Error in {self.model_name}.generate_stream: {e}")
                    yield f"\n\nError: {str(e)}"

        class_name = f"Inference_{sanitized_name}"
        Inference.__name__ = class_name
        Inference.__qualname__ = class_name
        Inference.__module__ = __name__
        Inference = modal.concurrent(max_inputs=model_spec.scaling.max_inputs)(Inference)
        Inference = self.app.cls(
            image=self.image,
            gpu=model_spec.gpu.modal_config,
            scaledown_window=model_spec.scaling.scaledown_window,
            timeout=model_spec.scaling.timeout,
            volumes=self.volumes,
            serialized=True,
        )(Inference)
        globals()[class_name] = Inference
        return Inference

    def create_model_download_function(self, model_spec: ModelSpec) -> Any:
        """
        Create a download function for a specific model.

        Args:
            model_spec: Model specification

        Returns:
            Modal function for downloading the model
        """

        sanitized_name = model_spec.name.replace("-", "_")

        def download_model() -> None:
            """Download and cache model from HuggingFace."""
            from huggingface_hub import snapshot_download

            model_path = pathlib.Path("/vol/model") / model_spec.model_id

            if model_path.exists() and any(model_path.iterdir()):
                logger.info(f"Model {model_spec.model_id} already cached")
                return

            download_kwargs = {
                "repo_id": model_spec.model_id,
                "local_dir": str(model_path),
            }
            if model_spec.revision:
                download_kwargs["revision"] = model_spec.revision

            logger.info(f"Downloading {model_spec.model_id}...")
            snapshot_download(**download_kwargs)
            logger.info(f"✓ Downloaded {model_spec.model_id}")

        func_name = f"download_{sanitized_name}"
        download_model.__name__ = func_name
        download_model.__qualname__ = func_name
        download_model.__module__ = __name__
        download_model = self.app.function(
            timeout=3600,  # 1 hour for large models
            image=self.image,
            volumes={"/vol/model": self.volumes["/vol/model"]},
            serialized=True,
        )(download_model)
        globals()[func_name] = download_model
        return download_model

    def build_deployment(self) -> modal.App:
        """
        Build the complete multi-model deployment.

        Creates inference classes and download functions for all models,
        and sets up API endpoints for each model.

        Returns:
            Configured Modal app ready for deployment
        """
        logger.info(f"Building deployment: {self.spec.deployment.name}")
        logger.info(f"Models: {', '.join(self.spec.model_names)}")

        # Create inference classes and download functions for each model
        for model_spec in self.spec.models:
            logger.info(f"Setting up model: {model_spec.name}")

            # Create inference class
            inference_class = self.create_inference_class_for_model(model_spec)
            self.inference_classes[model_spec.name] = inference_class

            # Create download function
            download_fn = self.create_model_download_function(model_spec)
            # Store with unique name
            setattr(
                self.app, f"download_{model_spec.name.replace('-', '_')}", download_fn
            )

        # Update global registry for gateway usage
        global GLOBAL_DEPLOYMENT_SPEC, GLOBAL_MODEL_CLASSES
        GLOBAL_DEPLOYMENT_SPEC = self.spec
        GLOBAL_MODEL_CLASSES = self.inference_classes

        logger.info("✓ Deployment built successfully")
        self._create_api_gateway()
        return self.app

    def _create_api_gateway(self) -> None:
        """Create a FastAPI gateway that routes to each model deployment."""

        if self._api_registered:
            return

        from fastapi import FastAPI, HTTPException

        spec = GLOBAL_DEPLOYMENT_SPEC
        if spec is None:
            raise RuntimeError("Deployment spec not initialized for API gateway")

        fastapi_app = FastAPI(
            title=f"{spec.deployment.name} API",
            description=spec.deployment.description,
            version=spec.deployment.version or "1.0",
        )

        @fastapi_app.get("/models")
        def list_models() -> list[dict[str, Any]]:
            """List all available models in this deployment."""
            models = []
            for model in spec.models:
                models.append(
                    {
                        "name": model.name,
                        "model_id": model.model_id,
                        "gpu": f"{model.gpu.type.value} x{model.gpu.count}",
                        "max_model_len": model.vllm.max_model_len,
                        "max_tokens": model.sampling.max_tokens,
                    }
                )
            return models

        for model in spec.models:
            route = f"/models/{model.name}/generate"

            @fastapi_app.post(route)
            async def generate_endpoint(
                request: GenerateRequest,
                _model=model.name,
            ) -> GenerateResponse:
                try:
                    inference_cls = GLOBAL_MODEL_CLASSES[_model]
                    return await inference_cls.generate.remote.aio(request)
                except Exception as exc:  # pragma: no cover - propagated to client
                    logger.error("Error during %s.generate: %s", _model, exc)
                    raise HTTPException(status_code=500, detail=str(exc))

        gateway_name = f"{spec.deployment.name.replace('-', '_')}_gateway"

        def multi_model_api():
            return fastapi_app

        multi_model_api.__name__ = gateway_name
        multi_model_api.__qualname__ = gateway_name
        multi_model_api.__module__ = __name__
        multi_model_api = modal.asgi_app()(multi_model_api)
        multi_model_api = self.app.function(image=self.image, serialized=True)(multi_model_api)
        globals()[gateway_name] = multi_model_api
        self._api_registered = True

    def get_inference_class(self, model_name: str) -> Any:
        """
        Get inference class for a specific model.

        Args:
            model_name: Name of the model

        Returns:
            Inference class for the model

        Raises:
            KeyError: If model name not found
        """
        if model_name not in self.inference_classes:
            raise KeyError(f"Model '{model_name}' not found in deployment")
        return self.inference_classes[model_name]


# ============================================================================
# Utility functions
# ============================================================================


def create_deployment_from_spec_file(
    spec_path: str | pathlib.Path,
) -> MultiModelDeployment:
    """
    Create a deployment from a specification file.

    Args:
        spec_path: Path to YAML or JSON spec file

    Returns:
        MultiModelDeployment instance

    Example:
        >>> deployment = create_deployment_from_spec_file("specs/production.yaml")
        >>> app = deployment.build_deployment()
    """
    spec = DeploymentSpec.from_file(spec_path)
    return MultiModelDeployment(spec)


def validate_spec_file(spec_path: str | pathlib.Path) -> tuple[bool, str]:
    """
    Validate a deployment specification file.

    Args:
        spec_path: Path to spec file

    Returns:
        Tuple of (is_valid, message)

    Example:
        >>> valid, msg = validate_spec_file("specs/my-deployment.yaml")
        >>> if not valid:
        ...     print(f"Invalid spec: {msg}")
    """
    try:
        spec = DeploymentSpec.from_file(spec_path)
        return True, f"✓ Valid spec with {len(spec.models)} model(s)"
    except Exception as e:
        return False, f"✗ Invalid spec: {str(e)}"


def estimate_deployment_cost(spec: DeploymentSpec) -> dict[str, Any]:
    """
    Estimate the cost of a deployment (rough estimate).

    Args:
        spec: Deployment specification

    Returns:
        Dictionary with cost estimates

    Example:
        >>> spec = DeploymentSpec.from_file("specs/production.yaml")
        >>> costs = estimate_deployment_cost(spec)
        >>> print(f"Estimated: ${costs['total_hourly_max']}/hour")
    """
    # Modal GPU pricing ($/sec, converted to $/hour)
    gpu_prices_per_hour = {
        "B200": 0.001736 * 3600,  # $6.25/hour
        "H200": 0.001261 * 3600,  # $4.54/hour
        "H100": 0.001097 * 3600,  # $3.95/hour
        "A100-80GB": 0.000694 * 3600,  # $2.50/hour
        "A100-40GB": 0.000583 * 3600,  # $2.10/hour
        "L40S": 0.000542 * 3600,  # $1.95/hour
        "A10": 0.000306 * 3600,  # $1.10/hour
        "L4": 0.000222 * 3600,  # $0.80/hour
        "T4": 0.000164 * 3600,  # $0.59/hour
    }

    total_hourly_min = 0.0
    total_hourly_max = 0.0
    model_costs = []

    for model in spec.models:
        gpu_type = model.gpu.type.value
        gpu_count = model.gpu.count
        min_containers = model.scaling.min_containers
        max_containers = model.scaling.max_containers

        hourly_per_container = gpu_prices_per_hour.get(gpu_type, 1.0) * gpu_count
        min_cost = hourly_per_container * min_containers
        max_cost = hourly_per_container * max_containers

        total_hourly_min += min_cost
        total_hourly_max += max_cost

        model_costs.append(
            {
                "model": model.name,
                "gpu": f"{gpu_type} x{gpu_count}",
                "min_cost_hourly": min_cost,
                "max_cost_hourly": max_cost,
            }
        )

    return {
        "total_hourly_min": round(total_hourly_min, 2),
        "total_hourly_max": round(total_hourly_max, 2),
        "total_daily_min": round(total_hourly_min * 24, 2),
        "total_daily_max": round(total_hourly_max * 24, 2),
        "total_monthly_min": round(total_hourly_min * 730, 2),
        "total_monthly_max": round(total_hourly_max * 730, 2),
        "models": model_costs,
        "notes": [
            "These are rough estimates based on Modal GPU pricing",
            "Actual costs depend on usage patterns and scaling",
            "Scale-to-zero (min_containers=0) reduces costs when idle",
        ],
    }
