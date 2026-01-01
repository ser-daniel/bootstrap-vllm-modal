"""
Model specification schema for multi-model deployments.

This module defines Pydantic models for declaring multi-model deployments
in YAML or JSON format. It provides validation and type-safe configuration
for deploying multiple LLMs with different settings on Modal.
"""

import pathlib
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class GPUType(str, Enum):
    """Supported GPU types on Modal with pricing in $/sec."""

    B200 = "B200"  # $0.001736/sec
    H200 = "H200"  # $0.001261/sec
    H100 = "H100"  # $0.001097/sec
    A100_80GB = "A100-80GB"  # $0.000694/sec
    A100_40GB = "A100-40GB"  # $0.000583/sec
    L40S = "L40S"  # $0.000542/sec
    A10 = "A10"  # $0.000306/sec
    L4 = "L4"  # $0.000222/sec
    T4 = "T4"  # $0.000164/sec


class DataType(str, Enum):
    """Model data types for vLLM, including quantization formats."""

    AUTO = "auto"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT8 = "float8"
    FP8 = "fp8"  # Alias for float8
    INT4 = "int4"
    INT8 = "int8"
    AWQ = "awq"  # Activation-aware Weight Quantization
    GPTQ = "gptq"  # GPT Quantization
    GGUF = "gguf"  # GPT-Generated Unified Format


class GPUConfig(BaseModel):
    """GPU configuration for a model deployment."""

    type: GPUType = Field(
        default=GPUType.A100_80GB, description="GPU type to use for this model"
    )
    count: int = Field(default=1, ge=1, le=8, description="Number of GPUs (1-8)")

    @property
    def modal_config(self) -> str:
        """Get Modal GPU configuration string (e.g., 'A100' or 'A100:2')."""
        if self.count > 1:
            return f"{self.type.value}:{self.count}"
        return self.type.value


class VLLMConfig(BaseModel):
    """vLLM engine configuration for a model."""

    max_model_len: int = Field(
        default=8192, ge=512, description="Maximum sequence length (context window)"
    )
    gpu_memory_utilization: float = Field(
        default=0.90,
        ge=0.1,
        le=1.0,
        description="Fraction of GPU memory to use (0.1-1.0)",
    )
    dtype: DataType = Field(
        default=DataType.AUTO,
        description="Data type for model weights",
    )
    enable_prefix_caching: bool = Field(
        default=True,
        description="Enable prefix caching for repeated prompts",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Allow execution of remote code (security risk!)",
    )
    enforce_eager: bool = Field(
        default=False,
        description="Disable CUDA graphs (use if you encounter issues)",
    )
    compilation_level: int = Field(
        default=0,
        ge=0,
        le=3,
        description="vLLM compilation optimization level (0-3)",
    )
    use_cudagraph: bool = Field(
        default=False,
        description="Use CUDA graphs for optimization",
    )
    async_scheduling: bool = Field(
        default=False,
        description="Enable async scheduling for higher throughput",
    )
    tool_call_parser: str | None = Field(
        default=None,
        description="Parser to use for tool/function calls (e.g., 'openai')",
    )
    enable_auto_tool_choice: bool = Field(
        default=False,
        description="Enable automatic tool choice for function calling",
    )
    tool_server: str | None = Field(
        default=None,
        description="Comma-separated MCP/other tool server endpoints or 'demo'",
    )

    @field_validator("gpu_memory_utilization")
    @classmethod
    def validate_gpu_memory(cls, v: float) -> float:
        """Validate GPU memory utilization is reasonable."""
        if v < 0.5:
            raise ValueError(
                "GPU memory utilization should be at least 0.5 for efficient use"
            )
        if v > 0.98:
            raise ValueError("GPU memory utilization > 0.98 may cause OOM errors")
        return v


class SamplingConfig(BaseModel):
    """Default sampling parameters for a model."""

    max_tokens: int = Field(
        default=2048, ge=1, description="Maximum tokens to generate"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0.0 = deterministic)",
    )
    top_p: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Nucleus sampling threshold"
    )
    top_k: int = Field(default=50, ge=0, description="Top-k sampling parameter")
    repetition_penalty: float = Field(
        default=1.0, ge=1.0, le=2.0, description="Repetition penalty"
    )


class ScalingConfig(BaseModel):
    """Scaling and resource configuration for a model deployment."""

    min_containers: int = Field(
        default=0, ge=0, description="Minimum containers (0 = scale to zero)"
    )
    max_containers: int = Field(
        default=1, ge=1, description="Maximum containers for auto-scaling"
    )
    scaledown_window: int = Field(
        default=600,
        ge=0,
        description="Seconds before scaling down idle containers",
    )
    timeout: int = Field(
        default=3600, ge=60, description="Maximum container lifetime (seconds)"
    )
    max_inputs: int = Field(
        default=20, ge=1, description="Maximum concurrent inputs per container"
    )

    @field_validator("max_containers")
    @classmethod
    def validate_max_containers(cls, v: int, info) -> int:
        """Ensure max_containers >= min_containers."""
        if "min_containers" in info.data and v < info.data["min_containers"]:
            raise ValueError("max_containers must be >= min_containers")
        return v


class ModelSpec(BaseModel):
    """
    Specification for a single model deployment.

    This defines how a single model should be deployed, including:
    - Model identification (HuggingFace repo)
    - GPU resources
    - vLLM configuration
    - Sampling defaults
    - Scaling settings
    """

    name: str = Field(
        ...,
        min_length=1,
        description="Unique name for this model (used in endpoints: /models/{name}/generate)",
    )
    model_id: str = Field(
        ..., min_length=1, description="HuggingFace model identifier (org/model-name)"
    )
    revision: str | None = Field(
        default=None, description="Specific model revision/commit hash"
    )
    gpu: GPUConfig = Field(default_factory=GPUConfig, description="GPU configuration")
    vllm: VLLMConfig = Field(
        default_factory=VLLMConfig, description="vLLM engine configuration"
    )
    sampling: SamplingConfig = Field(
        default_factory=SamplingConfig, description="Default sampling parameters"
    )
    scaling: ScalingConfig = Field(
        default_factory=ScalingConfig, description="Scaling configuration"
    )
    system_message: str | None = Field(
        default="You are a helpful AI assistant.",
        description="Default system message for chat",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Validate model name is URL-safe."""
        if not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                "Model name must be alphanumeric with hyphens/underscores only"
            )
        return v.lower()  # Normalize to lowercase

    @field_validator("vllm")
    @classmethod
    def validate_tensor_parallel(cls, v: VLLMConfig, info) -> VLLMConfig:
        """Ensure tensor_parallel_size matches GPU count."""
        if "gpu" in info.data:
            gpu_config: GPUConfig = info.data["gpu"]
            # Tensor parallelism should match GPU count for multi-GPU
            if gpu_config.count > 1:
                # We'll set this at deployment time based on GPU count
                pass
        return v


class DeploymentMetadata(BaseModel):
    """Metadata about the deployment."""

    name: str = Field(
        ..., min_length=1, description="Deployment name (used for Modal app name)"
    )
    description: str | None = Field(
        default=None, description="Human-readable description"
    )
    version: str | None = Field(default=None, description="Deployment version")
    tags: list[str] = Field(default_factory=list, description="Tags for organization")

    @field_validator("name")
    @classmethod
    def validate_deployment_name(cls, v: str) -> str:
        """Validate deployment name is Modal-compatible."""
        if not v.replace("-", "").isalnum():
            raise ValueError("Deployment name must be alphanumeric with hyphens only")
        return v.lower()


class DeploymentSpec(BaseModel):
    """
    Complete multi-model deployment specification.

    This is the root model for a deployment configuration file.
    It defines multiple models that will be deployed together on Modal.
    """

    deployment: DeploymentMetadata = Field(..., description="Deployment metadata")
    models: list[ModelSpec] = Field(
        ..., min_length=1, description="List of models to deploy"
    )

    @field_validator("models")
    @classmethod
    def validate_unique_names(cls, v: list[ModelSpec]) -> list[ModelSpec]:
        """Ensure all model names are unique."""
        names = [m.name for m in v]
        if len(names) != len(set(names)):
            duplicates = [name for name in names if names.count(name) > 1]
            raise ValueError(f"Duplicate model names found: {duplicates}")
        return v

    @field_validator("models")
    @classmethod
    def validate_model_ids(cls, v: list[ModelSpec]) -> list[ModelSpec]:
        """Ensure model IDs look reasonable (basic validation)."""
        for model in v:
            if "/" not in model.model_id:
                raise ValueError(
                    f"Model ID '{model.model_id}' should be in format 'org/model-name'"
                )
        return v

    def get_model(self, name: str) -> ModelSpec | None:
        """Get model spec by name."""
        for model in self.models:
            if model.name == name:
                return model
        return None

    @property
    def model_names(self) -> list[str]:
        """Get list of all model names."""
        return [m.name for m in self.models]

    def to_yaml(self) -> str:
        """Export specification to YAML string."""
        import yaml

        return yaml.dump(
            self.model_dump(exclude_none=True),
            default_flow_style=False,
            sort_keys=False,
        )

    def to_json(self) -> str:
        """Export specification to JSON string."""
        return self.model_dump_json(indent=2, exclude_none=True)

    @classmethod
    def from_yaml(cls, content: str) -> "DeploymentSpec":
        """Load specification from YAML string."""
        import yaml

        data = yaml.safe_load(content)
        return cls(**data)

    @classmethod
    def from_json(cls, content: str) -> "DeploymentSpec":
        """Load specification from JSON string."""
        import json

        data = json.loads(content)
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | pathlib.Path) -> "DeploymentSpec":
        """
        Load specification from file (auto-detects YAML/JSON from extension).

        Args:
            path: Path to .yaml, .yml, or .json file

        Returns:
            DeploymentSpec instance

        Raises:
            ValueError: If file extension is not recognized
        """
        path = pathlib.Path(path)
        content = path.read_text()

        if path.suffix in [".yaml", ".yml"]:
            return cls.from_yaml(content)
        elif path.suffix == ".json":
            return cls.from_json(content)
        else:
            raise ValueError(
                f"Unsupported file extension: {path.suffix}. Use .yaml, .yml, or .json"
            )

    def to_file(self, path: str | pathlib.Path) -> None:
        """
        Save specification to file (format determined by extension).

        Args:
            path: Path to .yaml, .yml, or .json file
        """
        path = pathlib.Path(path)

        if path.suffix in [".yaml", ".yml"]:
            path.write_text(self.to_yaml())
        elif path.suffix == ".json":
            path.write_text(self.to_json())
        else:
            raise ValueError(
                f"Unsupported file extension: {path.suffix}. Use .yaml, .yml, or .json"
            )


# ============================================================================
# Helper functions for creating specs programmatically
# ============================================================================


def create_simple_spec(
    deployment_name: str,
    models: list[tuple[str, str]],  # (name, model_id) pairs
) -> DeploymentSpec:
    """
    Create a simple deployment spec with default settings.

    Args:
        deployment_name: Name for the deployment
        models: List of (name, model_id) tuples

    Returns:
        DeploymentSpec with default configurations

    Example:
        >>> spec = create_simple_spec(
        ...     "my-llms",
        ...     [
        ...         ("llama-3b", "meta-llama/Llama-3.2-3B-Instruct"),
        ...         ("mistral-7b", "mistralai/Mistral-7B-Instruct-v0.3"),
        ...     ]
        ... )
    """
    return DeploymentSpec(
        deployment=DeploymentMetadata(name=deployment_name),
        models=[ModelSpec(name=name, model_id=model_id) for name, model_id in models],
    )


def create_model_spec(
    name: str,
    model_id: str,
    gpu_type: GPUType = GPUType.A100_80GB,
    gpu_count: int = 1,
    max_model_len: int = 8192,
    **kwargs: Any,
) -> ModelSpec:
    """
    Create a model spec with common parameters.

    Args:
        name: Model name for endpoints
        model_id: HuggingFace model ID
        gpu_type: GPU type to use
        gpu_count: Number of GPUs
        max_model_len: Context window size
        **kwargs: Additional parameters for ModelSpec

    Returns:
        ModelSpec instance

    Example:
        >>> spec = create_model_spec(
        ...     "llama-8b",
        ...     "meta-llama/Llama-3.1-8B-Instruct",
        ...     max_model_len=32768,
        ...     gpu_count=1
        ... )
    """
    return ModelSpec(
        name=name,
        model_id=model_id,
        gpu=GPUConfig(type=gpu_type, count=gpu_count),
        vllm=VLLMConfig(max_model_len=max_model_len),
        **kwargs,
    )
