# Architecture & Design

This document describes the architecture and design decisions of bootstrap-modal-vllm.

## 🎯 Design Goals

1. **Model Flexibility**: Deploy any HuggingFace model with minimal configuration
2. **Production Ready**: Battle-tested patterns for scaling and reliability
3. **Developer Friendly**: Clear structure, good documentation, easy to customize
4. **Cost Effective**: Scale to zero, efficient resource usage
5. **Modular**: Easy to add/remove features without breaking core functionality

## 📦 Project Structure

```
bootstrap-modal-vllm/
├── src/bootstrap_modal_vllm/
│   ├── __init__.py           # Package exports
│   ├── api.py                # FastAPI endpoints (main entry point)
│   ├── inference.py          # vLLM inference engine wrapper
│   ├── models.py             # Pydantic request/response models
│   ├── image.py              # Modal container image configuration
│   ├── settings.py           # Configuration with env var support
│   ├── prompt.py             # Prompt formatting utilities
│   ├── cli.py                # CLI tools for model validation
│   ├── chunking.py           # Optional: Text chunking utilities
│   └── tokens.py             # Optional: Token counting utilities
├── presets/                  # Pre-configured model settings
│   ├── llama-3.2-3b.env
│   ├── mistral-7b.env
│   ├── qwen-7b.env
│   └── ...
├── examples/                 # Usage examples
├── .env.example              # Configuration template
├── README.md                 # User documentation
├── ARCHITECTURE.md           # This file
├── CONTRIBUTING.md           # Development guidelines
└── pyproject.toml            # Package configuration
```

## 🏗️ Architecture Overview

### Layer 1: Modal Infrastructure

```
┌─────────────────────────────────────────────────────────────┐
│                     Modal Platform                          │
│  (Serverless GPU compute with auto-scaling)                │
└─────────────────────────────────────────────────────────────┘
```

### Layer 2: Container Image (`image.py`)

```
┌─────────────────────────────────────────────────────────────┐
│  Modal Image (Debian + Dependencies)                        │
│  ├── vLLM (inference engine)                               │
│  ├── FastAPI (web framework)                               │
│  ├── Transformers (model loading)                          │
│  ├── HuggingFace Hub (model download)                      │
│  └── Optional dependencies (HTML processing, etc.)         │
└─────────────────────────────────────────────────────────────┘
```

### Layer 3: Core Application

```
┌─────────────────────────────────────────────────────────────┐
│                    api.py (Endpoints)                       │
│  ├── Health check                                          │
│  ├── Model info                                            │
│  ├── Generate (single)                                     │
│  ├── Generate (stream)                                     │
│  ├── Generate (batch)                                      │
│  └── Optional: HTML processing                             │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              inference.py (Inference Class)                 │
│  ├── Model loading & initialization                        │
│  ├── vLLM engine management                                │
│  ├── Prompt formatting                                     │
│  ├── Sampling parameter creation                           │
│  └── Token counting                                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  vLLM AsyncEngine                           │
│  (High-performance text generation)                         │
└─────────────────────────────────────────────────────────────┘
```

### Layer 4: Configuration & Utilities

```
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ settings.py  │  │  models.py   │  │  prompt.py   │
│              │  │              │  │              │
│ Environment  │  │ Pydantic     │  │ Templates    │
│ Variables    │  │ Models       │  │ & Formatting │
└──────────────┘  └──────────────┘  └──────────────┘
```

## 🔄 Request Flow

### 1. HTTP Request Arrives

```
Client → Modal Load Balancer → FastAPI Endpoint (api.py)
```

### 2. Request Validation

```
FastAPI → Pydantic Model (models.py) → Validation
```

### 3. Inference Class Instantiation

```
Endpoint → Inference() → Modal creates/reuses GPU container
```

### 4. Processing

```
Inference.generate()
  ├── Format prompt (with chat template if applicable)
  ├── Create sampling parameters (merge request + defaults)
  ├── Call vLLM engine
  └── Return response with token counts
```

### 5. Response

```
GenerateResponse → FastAPI → JSON → Client
```

## 🔑 Key Design Decisions

### 1. Modular Structure

**Why**: Separation of concerns makes the codebase easier to understand and customize.

- `api.py`: Only endpoint definitions
- `inference.py`: Only inference logic
- `models.py`: Only data models
- `settings.py`: Only configuration
- `image.py`: Only container setup

**Benefits**:
- Easy to find and modify specific functionality
- Can disable optional features (e.g., HTML processing) cleanly
- Testable components in isolation

### 2. Configuration via Environment Variables

**Why**: 12-factor app principles - configuration separate from code.

**Benefits**:
- Deploy same code with different models
- No code changes for configuration tweaks
- Easy to use presets
- Works well with CI/CD pipelines

**Example**:
```bash
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3 modal deploy src/bootstrap_modal_vllm/api.py
```

### 3. Factory Pattern for Inference Class

**Why**: Need to configure Modal class decorator with runtime settings.

```python
# inference.py
def create_inference_class(app, image, volumes):
    gpu_config = defaults.gpu.gpu_config  # Computed from settings
    
    @app.cls(gpu=gpu_config, ...)
    class Inference:
        ...
    
    return Inference
```

**Benefits**:
- GPU configuration from environment variables
- Reusable across different deployments
- Type-safe with proper IDE support

### 4. Pydantic for Configuration & Models

**Why**: Type safety, validation, and automatic documentation.

**Benefits**:
- Catches configuration errors early
- Auto-generated OpenAPI docs
- IDE autocomplete support
- Clear contracts between components

### 5. Optional Features via Environment Flags

**Why**: Not everyone needs HTML processing, chunking, etc.

```python
ENABLE_HTML_ENDPOINT = os.getenv("ENABLE_HTML_ENDPOINT", "false").lower() == "true"

if ENABLE_HTML_ENDPOINT:
    @app.function(...)
    async def html_to_text(...):
        ...
```

**Benefits**:
- Keeps core simple
- Users only deploy what they need
- Easy to add custom endpoints

### 6. Presets Directory

**Why**: Most users want to "just deploy a model" without tuning 20 parameters.

**Benefits**:
- Quick start for popular models
- Best practices encoded
- Copy-paste ready configurations
- Educational (shows optimal settings)

### 7. CLI Tools for Model Validation

**Why**: Debugging "model won't load" is frustrating. Validate before deploying.

```bash
python -m bootstrap_modal_vllm.cli validate meta-llama/Llama-3.2-3B-Instruct
python -m bootstrap_modal_vllm.cli estimate-gpu meta-llama/Llama-3.1-8B-Instruct
```

**Benefits**:
- Catch issues before expensive GPU deployment
- Estimate costs before committing
- Discover compatible models
- Better developer experience

## 🎨 Code Style & Patterns

### 1. Logging

Use structured logging with context:

```python
logger.info(f"Request {request_id[:8]}: Generated {tokens} tokens at {throughput:.2f} tok/s")
```

### 2. Error Handling

Always catch, log, and re-raise with context:

```python
try:
    result = await inference.generate(...)
except Exception as e:
    logger.error(f"Error in generate endpoint: {e}", exc_info=True)
    raise HTTPException(status_code=500, detail=str(e))
```

### 3. Type Hints

Use type hints everywhere:

```python
def create_inference_class(
    app: modal.App,
    image: modal.Image,
    volumes: dict
) -> Type[Inference]:
    ...
```

### 4. Docstrings

Document all public functions with purpose, args, and returns:

```python
def validate_model(model_name: str) -> dict:
    """
    Validate that a model exists on HuggingFace.
    
    Args:
        model_name: HuggingFace model name
        
    Returns:
        Dictionary with validation results
    """
```

### 5. Configuration Defaults

Always provide sensible defaults:

```python
gpu_type: str = Field(default="A100", description="GPU type")
```

## 🚀 Deployment Flow

1. **Local Development**: Edit code, test with `modal run`
2. **Configuration**: Set environment variables or use preset
3. **Deploy**: `modal deploy src/bootstrap_modal_vllm/api.py`
4. **Modal**:
   - Builds container image (cached after first build)
   - Downloads model to persistent volume (cached)
   - Creates endpoint URLs
   - Deploys serverless functions
5. **Auto-scaling**: Modal scales containers based on load
6. **Monitoring**: Use Modal dashboard or integrate custom monitoring

## 📊 Performance Considerations

### 1. Model Caching

Models are downloaded once to persistent Modal volumes:

```python
"/vol/model": modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
```

### 2. Prefix Caching

Enable for significant speedup on repeated prompts:

```python
ENABLE_PREFIX_CACHING=true
```

### 3. Tensor Parallelism

For large models, split across multiple GPUs:

```python
TENSOR_PARALLEL_SIZE=2
GPU_COUNT=2
```

### 4. Batch Processing

Use batch endpoint for multiple requests:

```python
# Processes requests concurrently on same GPU
await inference.generate_batch(requests)
```

### 5. Streaming

Stream responses for better UX:

```python
async for chunk in inference.generate_stream(request):
    yield chunk
```

## 🔒 Security Considerations

### 1. API Keys (Optional)

Add authentication in `api.py`:

```python
from fastapi.security.api_key import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != os.getenv("API_KEY"):
        raise HTTPException(status_code=403)
```

### 2. Rate Limiting

Implement in FastAPI middleware or use Modal's built-in rate limiting.

### 3. Input Validation

Pydantic models validate all inputs automatically.

### 4. Trust Remote Code

Only enable for trusted models:

```python
TRUST_REMOTE_CODE=false  # Default
```

## 🧪 Testing Strategy

1. **Unit Tests**: Test individual functions (settings, models, prompts)
2. **Integration Tests**: Test inference class locally (with mock vLLM)
3. **Deployment Tests**: Deploy to Modal staging environment
4. **Load Tests**: Use tools like Locust to test scaling

## 📈 Monitoring & Observability

### Built-in

- Modal dashboard shows request counts, latency, errors
- Logs automatically captured and searchable

### Custom (Optional)

- Add Prometheus metrics export
- Integrate OpenTelemetry for traces
- Custom logging to external services

## 🔄 Future Enhancements

Potential improvements (see CONTRIBUTING.md for details):

1. **Function Calling**: Add structured output support
2. **Multi-modal**: Support vision models
3. **Fine-tuning**: Add LoRA adapter support
4. **Observability**: Prometheus metrics, OpenTelemetry traces
5. **Security**: Built-in API key authentication, rate limiting
6. **Testing**: Comprehensive test suite
7. **CI/CD**: GitHub Actions for automated testing and deployment

## 📚 Related Documentation

- **README.md**: User guide and quick start
- **CONTRIBUTING.md**: Development guidelines
- **EXAMPLES.md**: Usage examples and tutorials
- **.env.example**: Configuration reference
- **presets/**: Model-specific configurations

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on:
- Code style
- Testing
- Pull request process
- Adding new features

---

**Questions?** Open an issue on GitHub!
