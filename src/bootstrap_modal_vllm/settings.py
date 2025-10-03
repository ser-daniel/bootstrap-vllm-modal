import os
import pathlib
from typing import Any

import pydantic
from pydantic import BaseModel, Field

VLLMConfig = Any  # can't install and use vllm in local env without cuda :(


class BindVLLMConfig(BaseModel):
    """Base class for configs that can be converted to vLLM configs."""

    model_config = pydantic.ConfigDict(extra="allow")

    def as_vllm_config(self, vllm_cls: type["VLLMConfig"]) -> "VLLMConfig":
        return vllm_cls(**self.model_dump())


class ModelSamplingParams(BindVLLMConfig):
    """
    Sampling parameters for text generation.

    These control how the model generates text. Adjust based on your use case:
    - Higher temperature = more creative/random
    - Lower temperature = more deterministic/focused
    - top_p and top_k control diversity
    """

    max_tokens: int = Field(
        default=2048,
        description="Maximum number of tokens to generate",
    )
    temperature: float | int = Field(
        default=0.7,
        description="Sampling temperature (0.0 = deterministic, higher = more random)",
    )
    top_p: float | None = Field(
        default=0.9,
        description="Nucleus sampling threshold",
    )
    top_k: int = Field(
        default=50,
        description="Top-k sampling parameter",
    )
    repetition_penalty: float = Field(
        default=1.0,
        description="Penalty for repeating tokens (1.0 = no penalty)",
    )
    presence_penalty: float = Field(
        default=0.0,
        description="Penalty for tokens that already appeared",
    )
    frequency_penalty: float = Field(
        default=0.0,
        description="Penalty based on token frequency in the text",
    )


class ModelChunkingParams(BaseModel):
    """
    Parameters for chunking long inputs.

    If your input is longer than max_model_len, it will be split into chunks.
    Set these based on your model's context window and your use case.
    """

    min_chunk_tokens: int = Field(
        default=1000,
        description="Minimum tokens per chunk",
    )
    max_chunk_tokens: int = Field(
        default=3000,
        description="Maximum tokens per chunk",
    )
    enabled: bool = Field(
        default=False,
        description="Whether to enable automatic chunking",
    )


class ModelCompilationParams(BindVLLMConfig):
    """
    Compilation parameters for vLLM optimization.

    These are advanced settings for performance tuning.
    """

    level: int = Field(
        default=0,
        description="Compilation level (0 = disabled, higher = more optimization)",
    )
    use_cudagraph: bool = Field(
        default=False,
        description="Use CUDA graphs for optimization (may cause issues with some models)",
    )


class ModelBaseSettings(BaseModel):
    """
    Basic model information.

    Configure which model to use from HuggingFace Hub.
    """

    name: str = Field(
        default="meta-llama/Llama-3.2-3B-Instruct",
        description="HuggingFace model name (org/model-name)",
    )
    revision: str | None = Field(
        default=None,
        description="Specific model revision/commit hash (None = latest)",
    )
    path: str | pathlib.Path = Field(
        default="/vol/model",
        description="Path where model will be cached",
    )


class ModelEngineSettings(BindVLLMConfig):
    """
    vLLM engine configuration.

    These settings control how the model is loaded and runs on the GPU.
    Adjust based on your model size and available GPU memory.
    """

    path: str | pathlib.Path = Field(
        default="/vol/model",
        description="Path to model files",
    )
    dtype: str = Field(
        default="auto",
        description="Data type for model weights (auto, float16, bfloat16, float32)",
    )
    gpu_memory_utilization: float = Field(
        default=0.90,
        description="Fraction of GPU memory to use (0.0-1.0)",
    )
    tensor_parallel_size: int = Field(
        default=1,
        description="Number of GPUs to split the model across",
    )
    max_model_len: int = Field(
        default=8192,
        description="Maximum sequence length (context window)",
    )
    enable_prefix_caching: bool = Field(
        default=True,
        description="Enable prefix caching for faster repeated prompts",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Allow execution of remote code from model repo (security risk!)",
    )
    disable_custom_all_reduce: bool = Field(
        default=True,
        description="Disable custom all-reduce kernel (may help with multi-GPU issues)",
    )
    enforce_eager: bool = Field(
        default=False,
        description="Disable CUDA graphs (use if you encounter issues)",
    )
    compilation_params: ModelCompilationParams = Field(
        default_factory=ModelCompilationParams,
        description="Compilation optimization settings",
    )


class PromptSettings(BaseModel):
    """
    Settings for prompt formatting.

    Customize how inputs are formatted for your specific use case.
    """

    system_message: str | None = Field(
        default="You are a helpful AI assistant.",
        description="System message prepended to conversations",
    )
    use_chat_template: bool = Field(
        default=True,
        description="Use the model's chat template for formatting",
    )
    add_generation_prompt: bool = Field(
        default=True,
        description="Add generation prompt suffix (usually needed for chat models)",
    )


class ModalGPUSettings(BaseModel):
    """
    GPU configuration for Modal deployment.

    Specifies which GPU type and count to use when deploying on Modal.
    """

    gpu_type: str = Field(
        default="A100",
        description="GPU type: A100, A10G, H100, T4, L4, L40S",
    )
    gpu_count: int | None = Field(
        default=None,
        description="Number of GPUs (None = auto-determined from tensor_parallel_size)",
    )

    @property
    def gpu_config(self) -> str:
        """
        Get Modal GPU configuration string.

        Returns:
            GPU config like "A100" or "A100:2"
        """
        if self.gpu_count and self.gpu_count > 1:
            return f"{self.gpu_type}:{self.gpu_count}"
        return self.gpu_type


class BatchProcessingSettings(BaseModel):
    """
    Batch processing configuration.

    Controls how batch requests are processed.
    """

    max_batch_size: int = Field(
        default=32,
        description="Maximum number of requests to process in a single batch",
    )
    use_native_batching: bool = Field(
        default=True,
        description="Use vLLM native batching (True) vs parallel individual requests (False)",
    )
    batch_timeout_ms: int = Field(
        default=100,
        description="Maximum time to wait for batching requests (milliseconds)",
    )


class ModalContainerSettings(BaseModel):
    """
    Container configuration for Modal deployment.

    Controls scaling, timeouts, and resource allocation.
    """

    min_containers: int = Field(
        default=0,
        description="Minimum containers (0 = scale to zero for cost savings)",
    )
    max_containers: int = Field(
        default=10,
        description="Maximum containers for auto-scaling",
    )
    scaledown_window: int = Field(
        default=300,
        description="Seconds to wait before scaling down idle containers",
    )
    timeout: int = Field(
        default=3600,
        description="Maximum container lifetime in seconds (1 hour)",
    )
    container_idle_timeout: int = Field(
        default=300,
        description="Seconds before idle container shuts down",
    )
    max_inputs: int = Field(
        default=512,
        description="Maximum concurrent inputs per container",
    )
    # Specific timeouts for different operations
    download_timeout: int = Field(
        default=3600,
        description="Timeout for model download in seconds (1 hour)",
    )
    health_check_timeout: int = Field(
        default=30,
        description="Timeout for health check endpoint in seconds",
    )
    api_max_inputs: int = Field(
        default=12,
        description="Maximum concurrent inputs for API endpoints",
    )


# Model cache directory (on Modal volume)
model_dir = pathlib.Path("/vol/model")
local_dir = pathlib.Path(__file__).parent.parent


class Defaults(BaseModel):
    """
    Default configuration for the vLLM deployment.

    Override these settings using environment variables:
    - MODEL_NAME: HuggingFace model name
    - MODEL_REVISION: Specific revision/commit
    - MAX_MODEL_LEN: Context window size
    - GPU_MEMORY_UTILIZATION: GPU memory fraction (0.0-1.0)
    - TENSOR_PARALLEL_SIZE: Number of GPUs
    - TEMPERATURE: Sampling temperature
    - MAX_TOKENS: Max generation tokens

    Examples of popular models:

    # Llama 3.2 3B Instruct (default)
    MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
    MAX_MODEL_LEN=8192

    # Mistral 7B Instruct
    MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
    MAX_MODEL_LEN=32768

    # Qwen 2.5 7B Instruct
    MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
    MAX_MODEL_LEN=32768

    # Llama 3.1 8B Instruct
    MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
    MAX_MODEL_LEN=131072

    # DeepSeek Coder 6.7B Instruct
    MODEL_NAME=deepseek-ai/deepseek-coder-6.7b-instruct
    MAX_MODEL_LEN=16384
    """

    model_config = pydantic.ConfigDict(frozen=True)
    local_dir: pathlib.Path = local_dir

    base: ModelBaseSettings = ModelBaseSettings(
        name=os.getenv("MODEL_NAME", "meta-llama/Llama-3.2-3B-Instruct"),
        revision=os.getenv("MODEL_REVISION", None),
        path=model_dir.as_posix(),
    )

    sampling: ModelSamplingParams = ModelSamplingParams(
        max_tokens=int(os.getenv("MAX_TOKENS", "2048")),
        temperature=float(os.getenv("TEMPERATURE", "0.7")),
        top_p=float(os.getenv("TOP_P", "0.9")) if os.getenv("TOP_P") else 0.9,
        top_k=int(os.getenv("TOP_K", "50")),
        repetition_penalty=float(os.getenv("REPETITION_PENALTY", "1.0")),
        presence_penalty=float(os.getenv("PRESENCE_PENALTY", "0.0")),
        frequency_penalty=float(os.getenv("FREQUENCY_PENALTY", "0.0")),
    )

    chunking: ModelChunkingParams = ModelChunkingParams(
        min_chunk_tokens=int(os.getenv("MIN_CHUNK_TOKENS", "1000")),
        max_chunk_tokens=int(os.getenv("MAX_CHUNK_TOKENS", "3000")),
        enabled=os.getenv("ENABLE_CHUNKING", "false").lower() == "true",
    )

    engine: ModelEngineSettings = ModelEngineSettings(
        path=base.path,
        gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.90")),
        tensor_parallel_size=int(os.getenv("TENSOR_PARALLEL_SIZE", "1")),
        dtype=os.getenv("DTYPE", "auto"),
        max_model_len=int(os.getenv("MAX_MODEL_LEN", "8192")),
        enable_prefix_caching=os.getenv("ENABLE_PREFIX_CACHING", "true").lower()
        == "true",
        trust_remote_code=os.getenv("TRUST_REMOTE_CODE", "false").lower() == "true",
        disable_custom_all_reduce=os.getenv("DISABLE_CUSTOM_ALL_REDUCE", "true").lower()
        == "true",
        enforce_eager=os.getenv("ENFORCE_EAGER", "false").lower() == "true",
        compilation_params=ModelCompilationParams(
            level=int(os.getenv("COMPILATION_LEVEL", "0")),
            use_cudagraph=os.getenv("USE_CUDAGRAPH", "false").lower() == "true",
        ),
    )

    prompt: PromptSettings = PromptSettings(
        system_message=os.getenv("SYSTEM_MESSAGE", "You are a helpful AI assistant."),
        use_chat_template=os.getenv("USE_CHAT_TEMPLATE", "true").lower() == "true",
        add_generation_prompt=os.getenv("ADD_GENERATION_PROMPT", "true").lower()
        == "true",
    )

    gpu: ModalGPUSettings = ModalGPUSettings(
        gpu_type=os.getenv("GPU_TYPE", "A100"),
        gpu_count=int(os.getenv("GPU_COUNT")) if os.getenv("GPU_COUNT") else None,
    )

    batch: BatchProcessingSettings = BatchProcessingSettings(
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "32")),
        use_native_batching=os.getenv("USE_NATIVE_BATCHING", "true").lower() == "true",
        batch_timeout_ms=int(os.getenv("BATCH_TIMEOUT_MS", "100")),
    )

    container: ModalContainerSettings = ModalContainerSettings(
        min_containers=int(os.getenv("MIN_CONTAINERS", "0")),
        max_containers=int(os.getenv("MAX_CONTAINERS", "10")),
        scaledown_window=int(os.getenv("SCALEDOWN_WINDOW", "300")),
        timeout=int(os.getenv("TIMEOUT", "3600")),
        container_idle_timeout=int(os.getenv("CONTAINER_IDLE_TIMEOUT", "300")),
        max_inputs=int(os.getenv("MAX_INPUTS", "512")),
        download_timeout=int(os.getenv("DOWNLOAD_TIMEOUT", "3600")),
        health_check_timeout=int(os.getenv("HEALTH_CHECK_TIMEOUT", "30")),
        api_max_inputs=int(os.getenv("API_MAX_INPUTS", "12")),
    )


defaults = Defaults()
