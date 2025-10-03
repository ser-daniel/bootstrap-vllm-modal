# Model Presets

This directory contains pre-configured environment files for popular models.
These presets provide optimized settings for each model out of the box.

## Usage

Deploy with a preset:

```bash
modal deploy src/bootstrap_modal_vllm/api.py --env-file presets/mistral-7b.env
```

Or copy to `.env` for local configuration:

```bash
cp presets/llama-3.2-3b.env .env
modal deploy src/bootstrap_modal_vllm/api.py
```

## Available Presets

### Small & Fast
- **llama-3.2-3b.env** - Llama 3.2 3B (default, T4/A10G compatible)
- **phi-3-mini.env** - Phi-3 Mini 3.8B (ultra-compact)

### Medium & Balanced
- **mistral-7b.env** - Mistral 7B with 32K context
- **qwen-7b.env** - Qwen 2.5 7B (multilingual)
- **llama-3.1-8b.env** - Llama 3.1 8B with 128K context

### Large & Powerful
- **llama-3.1-70b.env** - Llama 3.1 70B (multi-GPU)
- **mixtral-8x7b.env** - Mixtral 8x7B MoE

### Specialized
- **deepseek-coder.env** - DeepSeek Coder (code generation)
- **readerlm.env** - ReaderLM (HTML/document processing)

## Creating Custom Presets

Copy an existing preset and modify:

1. Change `MODEL_NAME` to your desired model
2. Adjust `MAX_MODEL_LEN` to match model's context window
3. Set `GPU_TYPE` based on memory requirements
4. Tune sampling parameters for your use case
5. Adjust `GPU_MEMORY_UTILIZATION` if you hit OOM errors

## GPU Requirements Guide

| Model Size | Min GPU    | Recommended        | Notes                    |
|-----------|------------|-------------------|--------------------------|
| < 3B      | T4 (16GB)  | A10G (24GB)       | Fast, budget-friendly    |
| 7B        | A10G (24GB)| A100 (40GB)       | Best price/performance   |
| 13B       | A100 (40GB)| A100 (80GB)       | Good for most tasks      |
| 30-70B    | A100 x2+   | A100 (80GB) x2+   | Requires tensor parallel |
| 70B+      | A100 x4+   | H100 x4+          | Production deployments   |

## Tips

- Start with lower `MAX_MODEL_LEN` to save memory
- Reduce `GPU_MEMORY_UTILIZATION` if you get OOM errors
- Enable `ENABLE_PREFIX_CACHING` for repeated prompts
- Use `TENSOR_PARALLEL_SIZE` for multi-GPU setups
