# Deployment Specifications

This directory contains example deployment specification files for multi-model vLLM deployments on Modal.

## Files

### `example-single.yaml`
A simple single-model deployment example. Good starting point for learning the spec format.

- **Model**: Llama 3.2 3B Instruct
- **Use case**: General-purpose assistant
- **Cost**: Low (scales to zero)

### `example-multi.yaml`
Multi-model deployment with three models optimized for different tasks.

- **Models**: 
  - Llama 3.2 3B (fast general tasks)
  - Mistral 7B (complex tasks, long context)
  - DeepSeek Coder (code generation)
- **Use case**: Diverse workload with specialized models
- **Cost**: Medium

### `example-production.yaml`
Production-ready configuration with high availability and multiple specialized models.

- **Models**:
  - Llama 3.1 8B (primary, always available)
  - Llama 3.2 3B on T4 (fast, cost-effective)
  - Qwen 2.5 7B (multilingual)
  - DeepSeek Coder (code specialist)
- **Use case**: Production API with SLA requirements
- **Cost**: Higher (maintains minimum containers)

## Usage

### 1. Validate a Spec

```bash
python -m vllm_forge.cli validate-spec specs/example-multi.yaml
```

### 2. Estimate Costs

```bash
python -m vllm_forge.cli estimate-cost specs/example-production.yaml
```

### 3. List Models in Spec

```bash
python -m vllm_forge.cli list-spec specs/example-multi.yaml
```

### 4. Deploy with Spec

```bash
# Deploy using the multi-model system
modal deploy src/vllm_forge/multi_api.py --spec specs/example-multi.yaml
```

## Creating Your Own Spec

### Interactive Generation

```bash
python -m vllm_forge.cli generate-spec specs/my-deployment.yaml
```

### Manual Creation

Copy one of the examples and modify it:

```bash
cp specs/example-single.yaml specs/my-deployment.yaml
# Edit specs/my-deployment.yaml
```

## Spec Format Reference

```yaml
deployment:
  name: string           # Deployment name (used for Modal app)
  description: string    # Optional description
  version: string        # Optional version
  tags: [string]         # Optional tags

models:
  - name: string         # Model name for endpoints (/models/{name}/generate)
    model_id: string     # HuggingFace model ID (org/model-name)
    revision: string     # Optional git revision/tag
    
    gpu:
      type: enum         # A100, A10G, H100, T4, L4, L40S
      count: int         # Number of GPUs (1-8)
    
    vllm:
      max_model_len: int               # Context window size
      gpu_memory_utilization: float    # 0.0-1.0
      dtype: enum                      # auto, float16, bfloat16, float32
      enable_prefix_caching: bool
      trust_remote_code: bool
      enforce_eager: bool
      compilation_level: int           # 0-3
      use_cudagraph: bool
    
    sampling:
      max_tokens: int
      temperature: float
      top_p: float
      top_k: int
      repetition_penalty: float
    
    scaling:
      min_containers: int              # Minimum containers (0 = scale to zero)
      max_containers: int              # Maximum containers
      scaledown_window: int            # Seconds before scaling down
      timeout: int                     # Max container lifetime (seconds)
      max_inputs: int                  # Max concurrent inputs per container
    
    system_message: string             # Default system message for chat
```

## GPU Types and Costs

Approximate Modal pricing (as of 2024):

| GPU Type | VRAM | Cost/hour | Best For |
|----------|------|-----------|----------|
| T4       | 16GB | $0.30     | Small models (<5B) |
| L4       | 24GB | $0.45     | Medium models (5-7B) |
| A10G     | 24GB | $0.50     | Medium models with good performance |
| A100     | 40GB | $1.10     | Most models (7-13B) |
| A100     | 80GB | $1.60     | Large models or long context |
| H100     | 80GB | $2.50     | Cutting-edge performance |

## Tips

1. **Start small**: Begin with `example-single.yaml` and add models as needed
2. **Scale to zero**: Set `min_containers: 0` for dev/staging to save costs
3. **High availability**: Set `min_containers: 2+` for production
4. **Match GPU to model**: Use CLI tools to estimate requirements
5. **Enable caching**: Always use `enable_prefix_caching: true` for better performance
6. **Test before production**: Validate and estimate costs before deploying

## Validation Checks

The spec validator will check:
- ✅ All required fields are present
- ✅ Model IDs are in correct format (org/model-name)
- ✅ Model names are unique
- ✅ GPU memory utilization is reasonable (0.5-0.98)
- ✅ Scaling config is valid (max >= min)
- ✅ All enum values are valid

## Next Steps

After creating your spec:

1. Validate it: `python -m vllm_forge.cli validate-spec specs/your-spec.yaml`
2. Estimate costs: `python -m vllm_forge.cli estimate-cost specs/your-spec.yaml`
3. Review and adjust based on your needs
4. Deploy to Modal
5. Monitor and scale as needed

For more information, see the main [README.md](../README.md) and [ARCHITECTURE.md](../ARCHITECTURE.md).
