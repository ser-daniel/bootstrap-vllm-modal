# 📚 Configuration Examples & Use Cases

This guide provides detailed examples for configuring and using `bootstrap-modal-vllm` with different models and for various use cases.

## Table of Contents

- [Popular Model Configurations](#popular-model-configurations)
- [Use Case Examples](#use-case-examples)
- [Performance Tuning](#performance-tuning)
- [Common Patterns](#common-patterns)
- [Troubleshooting](#troubleshooting)

---

## Popular Model Configurations

### Llama 3.2 3B Instruct (Default)

**Best for:** General-purpose tasks, fast inference, cost-effective deployments

```bash
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
MAX_MODEL_LEN=8192
GPU_MEMORY_UTILIZATION=0.90
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0.7
MAX_TOKENS=2048
```

**Characteristics:**
- ⚡ Very fast inference
- 💰 Cost-effective (runs on single GPU)
- 🎯 Good for most common tasks
- 📦 Small memory footprint (~6GB)

**GPU Requirements:** A100 40GB or smaller

---

### Llama 3.1 8B Instruct

**Best for:** Long documents, RAG systems, complex reasoning

```bash
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MAX_MODEL_LEN=131072  # 128k context!
GPU_MEMORY_UTILIZATION=0.95
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0.7
MAX_TOKENS=4096
ENABLE_PREFIX_CACHING=true
```

**Characteristics:**
- 🚀 Massive 128k context window
- 🧠 Better reasoning than smaller models
- 📚 Perfect for long document processing
- ⚠️ Requires more GPU memory

**GPU Requirements:** A100 80GB for full context, or 2x A100 40GB

**Memory vs Context Trade-off:**
```bash
# For 32k context (most use cases)
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.90

# For 64k context
MAX_MODEL_LEN=65536
GPU_MEMORY_UTILIZATION=0.93

# For full 128k context
MAX_MODEL_LEN=131072
GPU_MEMORY_UTILIZATION=0.95
# or use TENSOR_PARALLEL_SIZE=2
```

---

### Mistral 7B Instruct v0.3

**Best for:** Efficient production deployments, instruction following, chat

```bash
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.90
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0.7
MAX_TOKENS=2048
REPETITION_PENALTY=1.05
```

**Characteristics:**
- ⚡ Excellent speed/quality ratio
- 🎯 Superior instruction following
- 💰 Very cost-effective
- 🔧 Works great with lower temps (0.3-0.7)

**GPU Requirements:** A100 40GB (can even run on T4 16GB with reduced context)

**For T4 deployment:**
```bash
GPU_MEMORY_UTILIZATION=0.85
MAX_MODEL_LEN=8192
```

---

### Qwen 2.5 7B Instruct

**Best for:** Multilingual tasks, mathematics, code generation

```bash
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.90
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0.7
MAX_TOKENS=2048
```

**Characteristics:**
- 🌐 Excellent multilingual support
- 🧮 Strong math capabilities
- 💻 Good at code generation
- 📝 High-quality outputs

**GPU Requirements:** A100 40GB

---

### DeepSeek Coder 6.7B Instruct

**Best for:** Code generation, debugging, technical documentation

```bash
MODEL_NAME=deepseek-ai/deepseek-coder-6.7b-instruct
MAX_MODEL_LEN=16384
GPU_MEMORY_UTILIZATION=0.90
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0.2
MAX_TOKENS=1024
SYSTEM_MESSAGE=You are an expert programmer. Write clean, efficient, well-documented code.
```

**Characteristics:**
- 💻 Specialized for code
- 🎯 Excellent at following coding conventions
- 📚 Good with multiple programming languages
- 🔍 Great for code review and debugging

**GPU Requirements:** A100 40GB

---

### ReaderLM v2 (HTML Processing)

**Best for:** Web scraping, HTML to Markdown, content extraction

```bash
MODEL_NAME=jinaai/ReaderLM-v2
MAX_MODEL_LEN=256000
GPU_MEMORY_UTILIZATION=0.96
TENSOR_PARALLEL_SIZE=1
TEMPERATURE=0
MAX_TOKENS=256000
TRUST_REMOTE_CODE=true
ENABLE_CHUNKING=true
MIN_CHUNK_TOKENS=3800
MAX_CHUNK_TOKENS=7800
```

**Characteristics:**
- 📄 Specialized for HTML/web content
- 🔄 Massive context for long documents
- 🎯 Deterministic output (temp=0)
- ⚠️ Requires trust_remote_code

**GPU Requirements:** A100 80GB

---

## Use Case Examples

### 1. Chatbot / Conversational AI

**Recommended Model:** Mistral 7B or Llama 3.2 3B

```bash
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
MAX_MODEL_LEN=16384
TEMPERATURE=0.7
MAX_TOKENS=1024
REPETITION_PENALTY=1.05
SYSTEM_MESSAGE=You are a friendly and helpful AI assistant.
```

**API Usage:**
```python
import requests

response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "system", "content": "You are a friendly AI assistant."},
            {"role": "user", "content": "Tell me about quantum computing"},
            {"role": "assistant", "content": "Quantum computing uses..."},
            {"role": "user", "content": "How is it different from regular computing?"}
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }
)
```

---

### 2. Code Generation Assistant

**Recommended Model:** DeepSeek Coder or Qwen 2.5

```bash
MODEL_NAME=deepseek-ai/deepseek-coder-6.7b-instruct
MAX_MODEL_LEN=16384
TEMPERATURE=0.2
MAX_TOKENS=2048
TOP_P=0.95
SYSTEM_MESSAGE=You are an expert programmer. Provide clean, efficient code with comments.
```

**API Usage:**
```python
response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "system", "content": "You are an expert Python programmer."},
            {"role": "user", "content": "Write a function to merge two sorted arrays"}
        ],
        "temperature": 0.2,
        "max_tokens": 500
    }
)
```

---

### 3. Document Summarization

**Recommended Model:** Llama 3.1 8B (for long docs) or Mistral 7B

```bash
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MAX_MODEL_LEN=65536
TEMPERATURE=0.3
MAX_TOKENS=1024
TOP_P=0.9
```

**API Usage:**
```python
long_document = "..." # Your long document

response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "user", "content": f"Summarize this document concisely:\n\n{long_document}"}
        ],
        "temperature": 0.3,
        "max_tokens": 500
    }
)
```

---

### 4. Question Answering (RAG System)

**Recommended Model:** Llama 3.1 8B or Mistral 7B

```bash
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MAX_MODEL_LEN=32768
TEMPERATURE=0.1
MAX_TOKENS=512
TOP_K=10
ENABLE_PREFIX_CACHING=true
```

**API Usage:**
```python
context = "Retrieved context from your vector database..."
question = "What is the main topic?"

response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "system", "content": "Answer based only on the provided context."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ],
        "temperature": 0.1,
        "max_tokens": 200
    }
)
```

---

### 5. Creative Writing

**Recommended Model:** Llama 3.1 8B or Mistral 7B

```bash
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MAX_MODEL_LEN=16384
TEMPERATURE=0.9
TOP_P=0.95
MAX_TOKENS=4096
REPETITION_PENALTY=1.1
PRESENCE_PENALTY=0.2
```

**API Usage:**
```python
response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "system", "content": "You are a creative writer."},
            {"role": "user", "content": "Write the opening paragraph of a mystery novel"}
        ],
        "temperature": 0.9,
        "top_p": 0.95,
        "max_tokens": 500
    }
)
```

---

### 6. JSON/Structured Output

**Recommended Model:** Mistral 7B or Qwen 2.5

```bash
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
MAX_MODEL_LEN=4096
TEMPERATURE=0.1
MAX_TOKENS=1024
TOP_K=10
```

**API Usage:**
```python
response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "system", "content": "Respond only with valid JSON. No additional text."},
            {"role": "user", "content": 'Extract person info as JSON: "John Smith, 35, lives in NYC"'}
        ],
        "temperature": 0.1,
        "max_tokens": 200
    }
)
```

---

### 7. Translation

**Recommended Model:** Qwen 2.5 7B (best multilingual) or Llama 3.1 8B

```bash
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
MAX_MODEL_LEN=8192
TEMPERATURE=0.3
MAX_TOKENS=1024
```

**API Usage:**
```python
response = requests.post(
    "https://your-endpoint/generate",
    json={
        "messages": [
            {"role": "user", "content": "Translate to Spanish: Hello, how are you today?"}
        ],
        "temperature": 0.3,
        "max_tokens": 100
    }
)
```

---

### 8. Sentiment Analysis (Batch)

**Recommended Model:** Llama 3.2 3B (fast and efficient)

```bash
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
MAX_MODEL_LEN=2048
TEMPERATURE=0.1
MAX_TOKENS=20
```

**API Usage:**
```python
texts = [
    "I love this product!",
    "Terrible experience.",
    "It's okay, nothing special."
]

response = requests.post(
    "https://your-endpoint/generate-batch",
    json={
        "requests": [
            {
                "messages": [
                    {"role": "user", "content": f"Sentiment (positive/negative/neutral): {text}"}
                ],
                "temperature": 0.1,
                "max_tokens": 20
            }
            for text in texts
        ]
    }
)
```

---

## Performance Tuning

### Optimizing for Speed

```bash
# Use smaller models
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct

# Reduce context window
MAX_MODEL_LEN=4096

# Enable prefix caching
ENABLE_PREFIX_CACHING=true

# Higher GPU utilization
GPU_MEMORY_UTILIZATION=0.95

# Lower temperature = faster sampling
TEMPERATURE=0.3

# Enable compilation (experimental)
COMPILATION_LEVEL=1
USE_CUDAGRAPH=true
```

### Optimizing for Quality

```bash
# Use larger models
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct

# Larger context for better understanding
MAX_MODEL_LEN=32768

# Balanced temperature
TEMPERATURE=0.7

# Higher top_p for diversity
TOP_P=0.95

# More tokens for detailed responses
MAX_TOKENS=4096
```

### Optimizing for Cost

```bash
# Efficient model
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3

# Minimal context needed
MAX_MODEL_LEN=8192

# Lower GPU utilization (more room for batching)
GPU_MEMORY_UTILIZATION=0.85

# Shorter responses
MAX_TOKENS=512

# Enable prefix caching
ENABLE_PREFIX_CACHING=true
```

### Optimizing for Long Context

```bash
# Model with long context
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct

# Maximum context
MAX_MODEL_LEN=131072

# High GPU utilization
GPU_MEMORY_UTILIZATION=0.95

# Multiple GPUs if needed
TENSOR_PARALLEL_SIZE=2

# Enable prefix caching
ENABLE_PREFIX_CACHING=true
```

---

## Common Patterns

### Deterministic Outputs

For reproducible results (e.g., testing, structured data extraction):

```bash
TEMPERATURE=0.0
TOP_P=1.0
TOP_K=1
REPETITION_PENALTY=1.0
```

### Balanced Creativity

For general chat and assistance:

```bash
TEMPERATURE=0.7
TOP_P=0.9
TOP_K=50
REPETITION_PENALTY=1.05
```

### Maximum Creativity

For creative writing, brainstorming:

```bash
TEMPERATURE=1.0
TOP_P=0.95
TOP_K=100
REPETITION_PENALTY=1.1
PRESENCE_PENALTY=0.2
```

### Factual/Technical

For code, facts, technical content:

```bash
TEMPERATURE=0.2
TOP_P=0.95
TOP_K=10
REPETITION_PENALTY=1.0
```

---

## Troubleshooting

### Out of Memory

**Problem:** GPU runs out of memory

**Solutions:**
```bash
# Reduce context window
MAX_MODEL_LEN=4096

# Lower GPU utilization
GPU_MEMORY_UTILIZATION=0.80

# Use smaller model
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct

# Enable multi-GPU
TENSOR_PARALLEL_SIZE=2
```

### Slow Inference

**Problem:** Generation is too slow

**Solutions:**
```bash
# Enable prefix caching
ENABLE_PREFIX_CACHING=true

# Higher GPU utilization
GPU_MEMORY_UTILIZATION=0.95

# Use smaller model
MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3

# Reduce context window
MAX_MODEL_LEN=8192
```

### Poor Quality Outputs

**Problem:** Model outputs are not good enough

**Solutions:**
```bash
# Use larger model
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct

# Adjust temperature
TEMPERATURE=0.7  # Try different values

# Better system prompt
SYSTEM_MESSAGE=Be specific and detailed in your instructions

# More context
MAX_MODEL_LEN=16384
```

### Repetitive Outputs

**Problem:** Model repeats itself

**Solutions:**
```bash
# Increase repetition penalty
REPETITION_PENALTY=1.1

# Add presence penalty
PRESENCE_PENALTY=0.2
FREQUENCY_PENALTY=0.1

# Adjust temperature
TEMPERATURE=0.8
```

---

## Tips & Best Practices

1. **Start Small:** Begin with Llama 3.2 3B and scale up if needed
2. **Test Temperatures:** Try 0.1, 0.3, 0.7, 0.9 to find sweet spot
3. **Use Prefix Caching:** Always enable for production (huge speed boost)
4. **Monitor Costs:** Larger contexts = more compute = higher costs
5. **Batch When Possible:** Use batch endpoints for multiple requests
6. **System Prompts Matter:** Clear instructions = better outputs
7. **Context Window:** Only use what you need, larger = slower & costlier
8. **Model Selection:** Match model to task (don't use 70B for simple tasks)

---

For more examples, see `examples/usage_example.py` in the repository.