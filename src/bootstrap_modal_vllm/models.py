"""
Pydantic models for API requests and responses.

This module defines all the data models used by the API endpoints,
providing validation, serialization, and documentation.
"""

from typing import Any

from pydantic import BaseModel, Field


# ============================================================================
# CHAT & GENERATION MODELS
# ============================================================================


class Message(BaseModel):
    """A single message in a conversation."""

    role: str = Field(..., description="Role: 'system', 'user', or 'assistant'")
    content: str = Field(..., description="Message content")


class GenerateRequest(BaseModel):
    """Request for text generation."""

    messages: list[Message] | None = Field(
        None, description="Chat messages (for chat models)"
    )
    prompt: str | None = Field(
        None, description="Raw prompt text (alternative to messages)"
    )
    max_tokens: int | None = Field(None, description="Maximum tokens to generate")
    temperature: float | None = Field(None, description="Sampling temperature")
    top_p: float | None = Field(None, description="Top-p sampling")
    top_k: int | None = Field(None, description="Top-k sampling")
    repetition_penalty: float | None = Field(None, description="Repetition penalty")
    presence_penalty: float | None = Field(None, description="Presence penalty")
    frequency_penalty: float | None = Field(None, description="Frequency penalty")

    def model_post_init(self, __context: Any) -> None:
        """Validate that either messages or prompt is provided."""
        if not self.messages and not self.prompt:
            raise ValueError("Either 'messages' or 'prompt' must be provided")
        if self.messages and self.prompt:
            raise ValueError("Provide either 'messages' or 'prompt', not both")


class GenerateResponse(BaseModel):
    """Response from text generation."""

    text: str = Field(..., description="Generated text")
    tokens: int = Field(..., description="Number of tokens generated")
    prompt_tokens: int = Field(..., description="Number of tokens in prompt")


class BatchGenerateRequest(BaseModel):
    """Request for batch text generation."""

    requests: list[GenerateRequest] = Field(
        ..., description="List of generation requests"
    )


class BatchGenerateResponse(BaseModel):
    """Response from batch generation."""

    responses: list[GenerateResponse] = Field(..., description="List of responses")


# ============================================================================
# OPTIONAL: HTML PROCESSING MODELS
# ============================================================================


class HtmlChunk(BaseModel):
    """A chunk of HTML content."""

    html: str = Field(..., description="HTML content")


class HtmlToTextRequest(BaseModel):
    """Request for HTML to text conversion."""

    chunks: list[HtmlChunk] = Field(..., description="List of HTML chunks to process")


class HtmlToTextResponse(BaseModel):
    """Response from HTML to text conversion."""

    results: list[dict[str, str]] = Field(
        ..., description="List of results with html and markdown keys"
    )


# ============================================================================
# HEALTH & INFO MODELS
# ============================================================================


class HealthCheckResponse(BaseModel):
    """Response from health check endpoint."""

    status: str = Field(..., description="Health status: 'healthy' or 'unhealthy'")
    model: str = Field(..., description="Model name")
    version: str = Field(..., description="Package version")


class ModelInfoResponse(BaseModel):
    """Response from model info endpoint."""

    model_name: str = Field(..., description="HuggingFace model name")
    max_tokens: int = Field(..., description="Maximum tokens per generation")
    max_model_len: int = Field(..., description="Maximum sequence length (context)")
    gpu_type: str = Field(..., description="GPU type (e.g., A100, H100)")
    gpu_count: int = Field(..., description="Number of GPUs")
    tensor_parallel_size: int = Field(..., description="Tensor parallelism size")
    temperature: float = Field(..., description="Default temperature")
    enable_prefix_caching: bool = Field(
        ..., description="Whether prefix caching is enabled"
    )
