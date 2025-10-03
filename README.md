# 🚀 bootstrap-modal-vllm

**Deploy any HuggingFace model with vLLM on Modal in minutes.** 

A production-ready template for running custom LLM inference endpoints on serverless GPUs. Just change the `MODEL_NAME` environment variable and you're ready to go - no complex configuration required.

## ✨ Features

- **🎯 Any Model, Any Task**: Deploy Llama, Mistral, Qwen, or any HuggingFace model with a simple config change
- **⚡ High Performance**: Built on vLLM for maximum throughput and low latency
- **📦 Batch Processing**: Efficient batch inference with automatic parallelization
- **🔧 Fully Configurable**: Environment variables for easy customization without code changes
- **📊 Auto-scaling**: Modal handles scaling from zero to hundreds of requests
- **💾 Smart Caching**: Automatic model caching and prefix caching for faster responses
- **🔌 REST API**: FastAPI endpoint ready for production use
- **📝 Chat & Completion**: Supports both chat and text completion formats

## 🏃 Quick Start

### Prerequisites

1. **Modal Account**: Sign up at [modal.com](https://modal.com)
2. **Modal CLI**: Install and authenticate
   ```bash
   uv tool install modal
   modal setup
   ```
3. **HuggingFace Token** (optional): Only needed for gated models like Llama
   ```bash
   modal secret create huggingface-token HF_TOKEN=your_token_here
   ```

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_GITHUB_USERNAME/bootstrap-modal-vllm.git
   cd bootstrap-modal-vllm
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```

3. **Configure your model** (optional - change any model!)
   ```bash
   cp .env.example .env
   # Edit MODEL_NAME to use any HuggingFace model
   # e.g., MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
   ```

### Deploy to Modal

```bash
# Deploy with default settings (Llama 3.2 3B)
modal deploy src/bootstrap_modal_vllm/api.py

# Or override the model with environment variables (no code changes needed!)
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3 modal deploy src/bootstrap_modal_vllm/api.py

# Want to try a different model? Just change MODEL_NAME:
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct MAX_MODEL_LEN=32768 modal deploy src/bootstrap_modal_vllm/api.py
```

That's it! Your endpoint is now live 🎉

> **💡 Tip:** To switch models, just redeploy with a different `MODEL_NAME`. No code changes required!

## 📖 Usage

### API Endpoint

After deployment, Modal provides you with a URL. Use it like this:

```bash
curl -X POST https://YOUR_MODAL_USERNAME--bootstrap-modal-vllm-generate.modal.run \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain quantum computing in simple terms"}
    ],
    "max_tokens": 500
  }'
```

### Python Client Example

```python
import requests

url = "https://YOUR_MODAL_USERNAME--bootstrap-modal-vllm-generate.modal.run"

# Simple chat completion
response = requests.post(
    url,
    json={
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
)

print(response.json())
```

### Streaming Response

```python
import requests

url = "https://YOUR_MODAL_USERNAME--bootstrap-modal-vllm-generate-stream.modal.run"

response = requests.post(
    url,
    json={
        "messages": [
            {"role": "user", "content": "Write a short poem about coding"}
        ]
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        print(line.decode('utf-8'))
```

## ⚙️ Configuration

### Environment Variables

All configuration is done via environment variables. See [.env.example](.env.example) for full details.

**Most Important Settings:**

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_NAME` | HuggingFace model name | `meta-llama/Llama-3.2-3B-Instruct` |
| `MAX_MODEL_LEN` | Context window size | `8192` |
| `TEMPERATURE` | Sampling temperature | `0.7` |
| `MAX_TOKENS` | Max tokens to generate | `2048` |
| `GPU_MEMORY_UTILIZATION` | GPU memory fraction | `0.90` |

### Popular Model Configurations

#### Llama 3.2 3B (Default - Fast & Efficient)
```bash
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
MAX_MODEL_LEN=8192
GPU_MEMORY_UTILIZATION=0.90
```

#### Mistral 7B (32k Context)
```bash
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.90
```

#### Llama 3.1 8B (128k Context!)
```bash
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MAX_MODEL_LEN=131072
GPU_MEMORY_UTILIZATION=0.95
```

#### Qwen 2.5 7B (Multilingual)
```bash
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.90
```

#### DeepSeek Coder (Code Generation)
```bash
MODEL_NAME=deepseek-ai/deepseek-coder-6.7b-instruct
MAX_MODEL_LEN=16384
TEMPERATURE=0.2
SYSTEM_MESSAGE=You are an expert programmer.
```

### Advanced Configuration

**Sampling Parameters** (control generation behavior):
- `TEMPERATURE`: 0.0 = deterministic, 1.0+ = creative
- `TOP_P`: Nucleus sampling threshold (0.9 recommended)
- `TOP_K`: Top-k sampling (50 recommended)
- `REPETITION_PENALTY`: Discourage repetition (1.0-1.2)

**Performance Tuning**:
- `ENABLE_PREFIX_CACHING`: Cache common prefixes (true recommended)
- `TENSOR_PARALLEL_SIZE`: Number of GPUs for model parallelism
- `COMPILATION_LEVEL`: 0-3, higher = more optimization (experimental)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       Modal Platform                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐      ┌──────────────────────────────┐    │
│  │   FastAPI   │─────▶│   Inference Class (GPU)      │    │
│  │  Endpoint   │      │                              │    │
│  └─────────────┘      │  • vLLM AsyncEngine          │    │
│                       │  • Batch Processing          │    │
│                       │  • Auto-scaling              │    │
│                       └──────────────────────────────┘    │
│                                    │                       │
│                                    ▼                       │
│                       ┌──────────────────────────────┐    │
│                       │   HuggingFace Model Cache    │    │
│                       │   (Persistent Volume)        │    │
│                       └──────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

## 📝 Project Structure

```
bootstrap-modal-vllm/
├── src/bootstrap_modal_vllm/
│   ├── api.py              # Modal app & FastAPI endpoints
│   ├── settings.py         # Configuration with env var support
│   ├── prompt.py           # Prompt formatting utilities
│   ├── chunking.py         # Optional text chunking
│   └── tokens.py           # Token counting utilities
├── .env.example            # Configuration template
├── README.md               # This file
└── pyproject.toml          # Python package config
```

## 🎯 Use Cases

This template is perfect for:

- **💬 Chatbots**: Deploy conversational AI with any chat model
- **📝 Content Generation**: Blog posts, emails, creative writing
- **🔍 Text Analysis**: Summarization, sentiment analysis, entity extraction
- **💻 Code Generation**: AI coding assistants
- **🌐 Translation**: Multilingual models like Qwen
- **📚 RAG Systems**: Fast inference for retrieval-augmented generation
- **🧪 Research**: Experiment with different models and parameters

## 🔧 Customization

### Custom Prompt Templates

Edit `src/bootstrap_modal_vllm/prompt.py`:

```python
def create_prompt(text: str) -> list[dict]:
    """Customize for your specific use case."""
    return [
        {"role": "system", "content": "Your custom system message"},
        {"role": "user", "content": f"Your custom template: {text}"}
    ]
```

### Custom Preprocessing

Add preprocessing logic in `api.py` before inference:

```python
def preprocess_input(text: str) -> str:
    # Your custom preprocessing
    return cleaned_text
```

### Enable Chunking for Long Documents

```bash
ENABLE_CHUNKING=true
MIN_CHUNK_TOKENS=1000
MAX_CHUNK_TOKENS=3000
```

### Optional: HTML to Text/Markdown Endpoint

The template includes an optional `html-to-text` endpoint that demonstrates processing HTML content (useful for web scraping, document conversion, etc.). This is an example use case and can be removed if not needed.

**Example usage:**
```python
import requests

url = "https://YOUR_MODAL_USERNAME--bootstrap-modal-vllm-html-to-text.modal.run"

response = requests.post(
    url,
    json={
        "chunks": [
            {"html": "<h1>Title</h1><p>This is a paragraph.</p>"}
        ]
    }
)

print(response.json())
```

**To remove this endpoint:**
- Delete the `html_to_text` function in `api.py`
- Optionally remove `chunking.py` if you don't need semantic chunking

## 🐛 Troubleshooting

### Out of Memory Errors
- Reduce `GPU_MEMORY_UTILIZATION` (try 0.85 or 0.80)
- Reduce `MAX_MODEL_LEN`
- Use smaller model or enable `TENSOR_PARALLEL_SIZE=2`

### Model Download Fails
- Check HuggingFace token for gated models
- Verify model name is correct
- Check internet connectivity in Modal container

### Slow Inference
- Enable `ENABLE_PREFIX_CACHING=true`
- Increase `GPU_MEMORY_UTILIZATION`
- Try `COMPILATION_LEVEL=1` (experimental)

### Model Crashes on Startup
- Set `ENFORCE_EAGER=true` to disable CUDA graphs
- Set `TRUST_REMOTE_CODE=true` if model requires it
- Check model compatibility with vLLM

## 📊 Performance Tips

1. **Use appropriate GPU**: A100 for large models, T4 for smaller ones
2. **Enable prefix caching**: Significantly speeds up repeated prompts
3. **Batch requests**: Use batch endpoints when possible
4. **Monitor costs**: Modal charges by GPU time
5. **Set scaledown_window**: Balance between cold starts and costs

## 👨‍💻 Development Setup

For local development with testing and linting tools:

```bash
# Install with development dependencies
uv sync --extra dev

# Or install all optional dependencies
uv sync --all-extras
```

This will install additional tools like pytest, black, isort, mypy, and more for development.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [vLLM](https://github.com/vllm-project/vllm) for high-performance inference
- Deployed on [Modal](https://modal.com) for serverless GPU compute
- Powered by [HuggingFace](https://huggingface.co) models

## 📚 Resources

- [vLLM Documentation](https://docs.vllm.ai/)
- [Modal Documentation](https://modal.com/docs)
- [HuggingFace Models](https://huggingface.co/models)
- [Chat Template Guide](https://huggingface.co/docs/transformers/chat_templating)

## 💡 Examples & Tutorials

Check out the [examples/](examples/) directory for:
- Different model configurations
- Custom prompt templates
- Integration examples
- Performance benchmarks

---

**Need help?** Open an issue or reach out on [GitHub Discussions](https://github.com/YOUR_GITHUB_USERNAME/bootstrap-modal-vllm/discussions)

**Star ⭐ this repo** if you find it useful!