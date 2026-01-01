"""
YAML Specification Loader

Loads and parses YAML spec files for multi-model deployments.
"""

import pathlib
from typing import Any

import yaml
from pydantic import BaseModel, Field

from vllm_forge.settings import (
    BatchProcessingSettings,
    ModalContainerSettings,
    ModalGPUSettings,
    ModelBaseSettings,
    ModelCompilationParams,
    ModelEngineSettings,
    ModelSamplingParams,
    PromptSettings,
)


class ModelGPUSpec(BaseModel):
    """GPU configuration from YAML spec."""

    type: str = Field(description="GPU type (e.g., A100, H100)")
    count: int = Field(default=1, description="Number of GPUs")


class ModelVLLMSpec(BaseModel):
    """vLLM engine configuration from YAML spec."""

    max_model_len: int = Field(default=8192)
    gpu_memory_utilization: float = Field(default=0.90)
    dtype: str = Field(default="auto")
    enable_prefix_caching: bool = Field(default=True)
    trust_remote_code: bool = Field(default=False)
    enforce_eager: bool = Field(default=False)
    compilation_level: int = Field(default=0)
    use_cudagraph: bool = Field(default=False)
    async_scheduling: bool = Field(default=False)
    tool_call_parser: str | None = Field(default=None)
    enable_auto_tool_choice: bool = Field(default=False)
    tool_server: str | None = Field(default=None)


class ModelSamplingSpec(BaseModel):
    """Sampling parameters from YAML spec."""

    max_tokens: int = Field(default=2048)
    temperature: float = Field(default=0.7)
    top_p: float = Field(default=0.9)
    top_k: int = Field(default=50)
    repetition_penalty: float = Field(default=1.0)
    presence_penalty: float = Field(default=0.0)
    frequency_penalty: float = Field(default=0.0)


class ModelScalingSpec(BaseModel):
    """Scaling configuration from YAML spec."""

    min_containers: int = Field(default=0)
    max_containers: int = Field(default=10)
    scaledown_window: int = Field(default=300)
    timeout: int = Field(default=3600)
    max_inputs: int = Field(default=512)


class ModelSpec(BaseModel):
    """Complete model specification from YAML."""

    name: str = Field(description="Model identifier/name")
    model_id: str = Field(description="HuggingFace model ID")
    revision: str | None = Field(default=None, description="Model revision")
    gpu: ModelGPUSpec = Field(description="GPU configuration")
    vllm: ModelVLLMSpec = Field(description="vLLM engine settings")
    sampling: ModelSamplingSpec = Field(description="Sampling parameters")
    scaling: ModelScalingSpec = Field(description="Scaling configuration")
    system_message: str = Field(
        default="You are a helpful AI assistant.",
        description="System message for the model",
    )


class DeploymentSpec(BaseModel):
    """Deployment metadata from YAML spec."""

    name: str = Field(description="Deployment name")
    description: str | None = Field(default=None)
    version: str | None = Field(default=None)
    tags: list[str] = Field(default_factory=list)


class VLLMForgeSpec(BaseModel):
    """Complete vLLM Forge specification."""

    deployment: DeploymentSpec = Field(description="Deployment metadata")
    models: list[ModelSpec] = Field(description="Model configurations")


def load_spec_from_yaml(spec_path: pathlib.Path | str) -> VLLMForgeSpec:
    """
    Load a vLLM Forge specification from a YAML file.

    Args:
        spec_path: Path to the YAML spec file

    Returns:
        Parsed VLLMForgeSpec object

    Raises:
        FileNotFoundError: If spec file doesn't exist
        yaml.YAMLError: If YAML is malformed
        pydantic.ValidationError: If spec doesn't match schema
    """
    original_path = pathlib.Path(spec_path)
    spec_path = original_path

    if not spec_path.exists():
        # Try common container locations when running inside Modal.
        candidates: list[pathlib.Path] = []

        # If the path is relative (e.g. "specs/foo.yaml"), look under
        # both /specs and /root/specs, which are the typical mount points
        # for the specs directory in the container.
        if not spec_path.is_absolute():
            candidates.append(pathlib.Path("/specs") / spec_path.name)
            candidates.append(pathlib.Path("/root/specs") / spec_path.name)

        # Also try interpreting the relative path as rooted at /root.
        candidates.append(pathlib.Path("/root") / spec_path)

        for candidate in candidates:
            if candidate.exists():
                spec_path = candidate
                break
        else:
            # None of the candidate locations exists
            raise FileNotFoundError(
                f"Spec file not found: {original_path} "
                f"(tried: {', '.join(str(c) for c in candidates)})"
            )

    with open(spec_path) as f:
        data = yaml.safe_load(f)

    return VLLMForgeSpec(**data)


def spec_to_settings(
    model_spec: ModelSpec, model_path: pathlib.Path | str = "/vol/model"
) -> tuple[
    ModelBaseSettings,
    ModelEngineSettings,
    ModelSamplingParams,
    PromptSettings,
    ModalGPUSettings,
    ModalContainerSettings,
]:
    """
    Convert a ModelSpec to vLLM Forge settings objects.

    Args:
        model_spec: The model specification from YAML
        model_path: Base path for model storage

    Returns:
        Tuple of settings objects: (base, engine, sampling, prompt, gpu, container)
    """
    # Ensure model_path is always a string
    model_path_str = (
        str(model_path) if isinstance(model_path, pathlib.Path) else model_path
    )

    base = ModelBaseSettings(
        name=model_spec.model_id,
        revision=model_spec.revision,
        path=model_path_str,
    )

    engine = ModelEngineSettings(
        path=model_path_str,
        max_model_len=model_spec.vllm.max_model_len,
        gpu_memory_utilization=model_spec.vllm.gpu_memory_utilization,
        dtype=model_spec.vllm.dtype,
        enable_prefix_caching=model_spec.vllm.enable_prefix_caching,
        trust_remote_code=model_spec.vllm.trust_remote_code,
        enforce_eager=model_spec.vllm.enforce_eager,
        async_scheduling=model_spec.vllm.async_scheduling,
        tool_call_parser=model_spec.vllm.tool_call_parser,
        enable_auto_tool_choice=model_spec.vllm.enable_auto_tool_choice,
        tool_server=model_spec.vllm.tool_server,
        tensor_parallel_size=model_spec.gpu.count,
        compilation_params=ModelCompilationParams(
            level=model_spec.vllm.compilation_level,
            use_cudagraph=model_spec.vllm.use_cudagraph,
        ),
    )

    sampling = ModelSamplingParams(
        max_tokens=model_spec.sampling.max_tokens,
        temperature=model_spec.sampling.temperature,
        top_p=model_spec.sampling.top_p,
        top_k=model_spec.sampling.top_k,
        repetition_penalty=model_spec.sampling.repetition_penalty,
        presence_penalty=model_spec.sampling.presence_penalty,
        frequency_penalty=model_spec.sampling.frequency_penalty,
    )

    prompt = PromptSettings(
        system_message=model_spec.system_message,
    )

    gpu = ModalGPUSettings(
        gpu_type=model_spec.gpu.type,
        gpu_count=model_spec.gpu.count if model_spec.gpu.count > 1 else None,
    )

    container = ModalContainerSettings(
        min_containers=model_spec.scaling.min_containers,
        max_containers=model_spec.scaling.max_containers,
        scaledown_window=model_spec.scaling.scaledown_window,
        timeout=model_spec.scaling.timeout,
        max_inputs=model_spec.scaling.max_inputs,
    )

    return base, engine, sampling, prompt, gpu, container
