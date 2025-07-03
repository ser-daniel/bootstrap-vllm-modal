import pathlib
from typing import Any

import pydantic
from pydantic import BaseModel, Field

VLLMConfig = Any  # can't install and use vllm in local env without cuda :(


class BindVLLMConfig(BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")

    def as_vllm_config(self, vllm_cls: type["VLLMConfig"]) -> "VLLMConfig":
        return vllm_cls(**self.model_dump())


class ModelSamplingParams(BindVLLMConfig):
    max_tokens: int
    temperature: float | int
    top_p: float | None = None
    top_k: int
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float


class ModelChunkingParams(BaseModel):
    min_chunk_tokens: int
    max_chunk_tokens: int


class ModelCompilationParams(BindVLLMConfig):
    level: int = 1
    use_cudagraph: bool = True


class ModelBaseSettings(BaseModel):
    name: str
    revision: str | None = None
    path: str | pathlib.Path


class ModelEngineSettings(BindVLLMConfig):
    path: str | pathlib.Path
    dtype: str = "float16"
    gpu_memory_utilization: float
    tensor_parallel_size: int
    max_model_len: int
    enable_prefix_caching: bool = True
    trust_remote_code: bool = True
    disable_custom_all_reduce: bool = True
    enforce_eager: bool = False
    compilation_params: ModelCompilationParams = Field(
        default_factory=ModelCompilationParams
    )


model_dir = pathlib.Path("/vol/model")
local_dir = pathlib.Path(__file__).parent.parent


class Defaults(BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)
    local_dir: pathlib.Path = local_dir

    base: ModelBaseSettings = ModelBaseSettings(
        name="jinaai/ReaderLM-v2",
        revision="1d07078459ee1e880a22d67387b5e683d50a6e4b",  # Use the default/main revision
        path=model_dir.as_posix(),
    )
    sampling: ModelSamplingParams = ModelSamplingParams(
        max_tokens=256000,  # Allow ~80% of input size for content-heavy chunks
        temperature=0,
        top_p=1,
        top_k=10,
        repetition_penalty=1,  # Reduced from 1.26 to prevent weird behavior
        presence_penalty=0.1,  # Reduced to allow natural text flow
        frequency_penalty=0.1,  # Reduced to prevent over-constraint
    )
    chunking: ModelChunkingParams = ModelChunkingParams(
        min_chunk_tokens=3800,
        max_chunk_tokens=7800,
    )
    engine: ModelEngineSettings = ModelEngineSettings(
        path=base.path,
        gpu_memory_utilization=0.96,
        tensor_parallel_size=1,
        dtype="float16",
        max_model_len=256000,
        enable_prefix_caching=True,
        trust_remote_code=True,
        disable_custom_all_reduce=True,
        enforce_eager=False,
        compilation_params=ModelCompilationParams(
            level=1,
            use_cudagraph=True,
        ),
    )


defaults = Defaults()
