#!/usr/bin/env python3
"""
CLI tools for bootstrap-modal-vllm.

Provides utilities for model validation, GPU estimation, and deployment.

Usage:
    python -m bootstrap_modal_vllm.cli --help
"""

import re
import sys
from typing import Optional

try:
    import requests
except ImportError:
    print("Error: requests library not installed. Install with: pip install requests")
    sys.exit(1)


# ============================================================================
# MODEL VALIDATION
# ============================================================================


def validate_model(model_name: str) -> dict:
    """
    Validate that a model exists on HuggingFace and is compatible with vLLM.

    Args:
        model_name: HuggingFace model name (e.g., "meta-llama/Llama-3.2-3B-Instruct")

    Returns:
        Dictionary with validation results and model info
    """
    print(f"🔍 Validating model: {model_name}")

    # Check if model exists on HuggingFace
    api_url = f"https://huggingface.co/api/models/{model_name}"

    try:
        response = requests.get(api_url, timeout=10)
        if response.status_code != 200:
            return {
                "valid": False,
                "error": f"Model not found on HuggingFace (status {response.status_code})",
            }

        model_info = response.json()

        # Extract useful information
        tags = model_info.get("tags", [])
        library_name = model_info.get("library_name", "unknown")
        pipeline_tag = model_info.get("pipeline_tag", "unknown")

        # Check if it's a text generation model
        is_text_gen = (
            "text-generation" in tags
            or pipeline_tag == "text-generation"
            or "conversational" in tags
        )

        # Check if it's a transformers model (vLLM requirement)
        is_transformers = library_name in ["transformers", "unknown"]

        # Try to get model size (from model card or tags)
        size_estimate = "unknown"
        for tag in tags:
            if any(x in tag.lower() for x in ["b", "billion", "m", "million"]):
                size_estimate = tag
                break

        result = {
            "valid": True,
            "model_name": model_name,
            "library": library_name,
            "pipeline_tag": pipeline_tag,
            "is_text_generation": is_text_gen,
            "is_transformers": is_transformers,
            "size_estimate": size_estimate,
            "tags": tags[:10],  # First 10 tags
        }

        # Print results
        print(f"\n✅ Model found on HuggingFace")
        print(f"   Library: {library_name}")
        print(f"   Pipeline: {pipeline_tag}")
        print(f"   Size: {size_estimate}")

        if is_text_gen and is_transformers:
            print(f"\n✅ Model appears compatible with vLLM")
        else:
            if not is_text_gen:
                print(f"\n⚠️  Warning: Model may not be a text-generation model")
            if not is_transformers:
                print(
                    f"\n⚠️  Warning: Model uses {library_name}, vLLM requires transformers"
                )

        return result

    except requests.exceptions.RequestException as e:
        return {
            "valid": False,
            "error": f"Network error: {str(e)}",
        }


# ============================================================================
# GPU ESTIMATION
# ============================================================================


def estimate_gpu_requirements(model_name: str, context_length: int = 8192) -> dict:
    """
    Estimate GPU requirements for a model.

    Args:
        model_name: HuggingFace model name
        context_length: Maximum context length

    Returns:
        Dictionary with GPU recommendations
    """
    print(f"\n🔧 Estimating GPU requirements for: {model_name}")
    print(f"   Context length: {context_length}")

    # Extract parameter count from model name
    size_pattern = r"(\d+(?:\.\d+)?)[bB]"
    match = re.search(size_pattern, model_name)

    if match:
        size_b = float(match.group(1))
    else:
        print("\n⚠️  Could not determine model size from name")
        return {"error": "Could not determine model size"}

    print(f"   Estimated size: {size_b}B parameters")

    # Rough estimates (very approximate):
    # - Model weights: ~2 bytes per parameter (fp16)
    # - KV cache: depends on context length and batch size
    # - Activation memory: 20-30% overhead

    model_memory_gb = size_b * 2  # fp16
    kv_cache_gb = (context_length / 1024) * (size_b / 7) * 0.5  # Very rough estimate
    total_memory_gb = model_memory_gb * 1.3 + kv_cache_gb  # 30% overhead

    # GPU recommendations
    recommendations = []

    if total_memory_gb <= 16:
        recommendations.append(
            {
                "gpu": "T4",
                "count": 1,
                "vram": "16 GB",
                "note": "Budget option, may be slow",
            }
        )

    if total_memory_gb <= 24:
        recommendations.append(
            {
                "gpu": "A10G or L4",
                "count": 1,
                "vram": "24 GB",
                "note": "Good balance of performance and cost",
            }
        )

    if total_memory_gb <= 40:
        recommendations.append(
            {
                "gpu": "A100",
                "count": 1,
                "vram": "40 GB",
                "note": "Recommended for most workloads",
            }
        )
    elif total_memory_gb <= 80:
        recommendations.append(
            {
                "gpu": "A100",
                "count": 1,
                "vram": "80 GB",
                "note": "For large models or long contexts",
            }
        )
    else:
        gpu_count = int(total_memory_gb / 40) + 1
        recommendations.append(
            {
                "gpu": "A100",
                "count": gpu_count,
                "vram": f"{gpu_count * 40} GB total",
                "note": f"Requires tensor parallelism (TENSOR_PARALLEL_SIZE={gpu_count})",
            }
        )

    print(f"\n💾 Estimated memory: ~{total_memory_gb:.1f} GB")
    print(f"\n📊 GPU Recommendations:")
    for rec in recommendations:
        print(f"\n   • {rec['gpu']}")
        print(f"     Count: {rec['count']}")
        print(f"     VRAM: {rec['vram']}")
        print(f"     Note: {rec['note']}")

    return {
        "model_size_b": size_b,
        "estimated_memory_gb": total_memory_gb,
        "recommendations": recommendations,
    }


# ============================================================================
# POPULAR MODELS LIST
# ============================================================================


POPULAR_MODELS = {
    "Small Models (< 5B)": [
        {
            "name": "meta-llama/Llama-3.2-3B-Instruct",
            "size": "3B",
            "context": "8K",
            "gpu": "T4/A10G",
            "notes": "Fast, efficient, good for most tasks",
        },
        {
            "name": "microsoft/Phi-3-mini-4k-instruct",
            "size": "3.8B",
            "context": "4K",
            "gpu": "T4",
            "notes": "Compact, good quality",
        },
    ],
    "Medium Models (5-10B)": [
        {
            "name": "mistralai/Mistral-7B-Instruct-v0.3",
            "size": "7B",
            "context": "32K",
            "gpu": "A10G/A100",
            "notes": "Excellent quality, long context",
        },
        {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "size": "7B",
            "context": "32K",
            "gpu": "A10G/A100",
            "notes": "Multilingual, strong performance",
        },
        {
            "name": "meta-llama/Llama-3.1-8B-Instruct",
            "size": "8B",
            "context": "128K",
            "gpu": "A100",
            "notes": "Very long context support",
        },
    ],
    "Large Models (10B+)": [
        {
            "name": "meta-llama/Llama-3.1-70B-Instruct",
            "size": "70B",
            "context": "128K",
            "gpu": "A100 x2+",
            "notes": "State-of-the-art quality, requires multi-GPU",
        },
        {
            "name": "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "size": "47B",
            "context": "32K",
            "gpu": "A100",
            "notes": "MoE architecture, efficient",
        },
    ],
    "Specialized Models": [
        {
            "name": "deepseek-ai/deepseek-coder-6.7b-instruct",
            "size": "6.7B",
            "context": "16K",
            "gpu": "A10G",
            "notes": "Code generation specialist",
        },
        {
            "name": "jinaai/ReaderLM-v2",
            "size": "1.5B",
            "context": "256K",
            "gpu": "A100",
            "notes": "HTML/document processing",
        },
    ],
}


def list_popular_models():
    """Print a curated list of popular vLLM-compatible models."""
    print("\n🌟 Popular vLLM-Compatible Models\n")
    print("=" * 80)

    for category, models in POPULAR_MODELS.items():
        print(f"\n📚 {category}")
        print("-" * 80)

        for model in models:
            print(f"\n   {model['name']}")
            print(
                f"   Size: {model['size']:8}  Context: {model['context']:6}  GPU: {model['gpu']}"
            )
            print(f"   → {model['notes']}")

    print("\n" + "=" * 80)
    print("\n💡 To use a model, set MODEL_NAME environment variable:")
    print(
        "   MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct modal deploy src/bootstrap_modal_vllm/api.py"
    )


# ============================================================================
# MAIN CLI
# ============================================================================


def main():
    """Main CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="bootstrap-modal-vllm CLI tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List popular models
  python -m bootstrap_modal_vllm.cli list-models

  # Validate a model
  python -m bootstrap_modal_vllm.cli validate mistralai/Mistral-7B-Instruct-v0.3

  # Estimate GPU requirements
  python -m bootstrap_modal_vllm.cli estimate-gpu meta-llama/Llama-3.1-8B-Instruct --context 32768
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # List models command
    subparsers.add_parser("list-models", help="List popular vLLM-compatible models")

    # Validate command
    validate_parser = subparsers.add_parser(
        "validate", help="Validate a model from HuggingFace"
    )
    validate_parser.add_argument(
        "model", help="HuggingFace model name (e.g., meta-llama/Llama-3.2-3B-Instruct)"
    )

    # Estimate GPU command
    estimate_parser = subparsers.add_parser(
        "estimate-gpu", help="Estimate GPU requirements for a model"
    )
    estimate_parser.add_argument("model", help="HuggingFace model name")
    estimate_parser.add_argument(
        "--context",
        type=int,
        default=8192,
        help="Maximum context length (default: 8192)",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Execute command
    if args.command == "list-models":
        list_popular_models()

    elif args.command == "validate":
        result = validate_model(args.model)
        if not result.get("valid"):
            print(f"\n❌ Error: {result.get('error')}")
            sys.exit(1)

    elif args.command == "estimate-gpu":
        result = estimate_gpu_requirements(args.model, args.context)
        if "error" in result:
            sys.exit(1)


if __name__ == "__main__":
    main()
