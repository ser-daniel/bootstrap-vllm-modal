#!/usr/bin/env python3
"""
CLI tools for vllm-forge.

Provides utilities for model validation, GPU estimation, deployment specs,
and multi-model management.

Usage:
    python -m vllm_forge.cli --help
"""

import os
import pathlib
import re
import subprocess
import sys
from typing import Optional

try:
    import requests
except ImportError:
    print("Error: requests library not installed. Install with: pip install requests")
    sys.exit(1)

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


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
        "   MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct modal deploy src/vllm_forge/api.py"
    )


# ============================================================================
# DEPLOYMENT SPEC COMMANDS
# ============================================================================


def validate_spec(spec_file: str):
    """Validate a deployment specification file."""
    from vllm_forge.multi_deploy import validate_spec_file

    print(f"🔍 Validating spec file: {spec_file}\n")

    valid, message = validate_spec_file(spec_file)

    if valid:
        print(f"✅ {message}")

        # Show details
        from vllm_forge.model_spec import DeploymentSpec

        spec = DeploymentSpec.from_file(spec_file)
        print(f"\nDeployment: {spec.deployment.name}")
        print(f"Models ({len(spec.models)}):")
        for model in spec.models:
            print(f"  • {model.name}: {model.model_id}")
            print(f"    GPU: {model.gpu.type.value} x{model.gpu.count}")
            print(f"    Context: {model.vllm.max_model_len}")
    else:
        print(f"❌ {message}")
        sys.exit(1)


def estimate_spec_cost(spec_file: str):
    """Estimate cost for a deployment spec."""
    from vllm_forge.model_spec import DeploymentSpec
    from vllm_forge.multi_deploy import estimate_deployment_cost

    print(f"💰 Estimating costs for: {spec_file}\n")

    spec = DeploymentSpec.from_file(spec_file)
    costs = estimate_deployment_cost(spec)

    print(f"Deployment: {spec.deployment.name}")
    print(f"=" * 80)

    print(f"\n📊 Per-Model Costs:")
    for model_cost in costs["models"]:
        print(f"\n  {model_cost['model']} ({model_cost['gpu']})")
        print(f"    Min: ${model_cost['min_cost_hourly']:.2f}/hour")
        print(f"    Max: ${model_cost['max_cost_hourly']:.2f}/hour")

    print(f"\n" + "=" * 80)
    print(f"\n💵 Total Estimated Costs:")
    print(
        f"  Hourly:  ${costs['total_hourly_min']:.2f} - ${costs['total_hourly_max']:.2f}"
    )
    print(
        f"  Daily:   ${costs['total_daily_min']:.2f} - ${costs['total_daily_max']:.2f}"
    )
    print(
        f"  Monthly: ${costs['total_monthly_min']:.2f} - ${costs['total_monthly_max']:.2f}"
    )

    print(f"\n📝 Notes:")
    for note in costs["notes"]:
        print(f"  • {note}")


def generate_spec(output_file: str, interactive: bool = True):
    """Generate a deployment specification file."""
    if not yaml:
        print("❌ Error: pyyaml not installed. Install with: pip install pyyaml")
        sys.exit(1)

    from vllm_forge.model_spec import (
        DeploymentMetadata,
        DeploymentSpec,
        GPUType,
        create_model_spec,
    )

    print("🚀 Generating deployment specification\n")

    if interactive:
        # Interactive mode
        deployment_name = input("Deployment name: ").strip() or "my-llm-deployment"
        num_models = int(input("Number of models (1-10): ") or "2")

        models = []
        for i in range(num_models):
            print(f"\n--- Model {i + 1} ---")
            name = input(f"  Model name (e.g., 'llama-3b'): ").strip()
            model_id = input(
                f"  HuggingFace ID (e.g., 'meta-llama/Llama-3.2-3B-Instruct'): "
            ).strip()
            gpu_type_str = (
                input(f"  GPU type (A100/A10G/H100/T4/L4/L40S) [A100]: ").strip()
                or "A100"
            )
            gpu_count = int(input(f"  GPU count [1]: ") or "1")
            max_len = int(input(f"  Max context length [8192]: ") or "8192")

            try:
                gpu_type = GPUType(gpu_type_str)
            except ValueError:
                print(f"  ⚠️  Invalid GPU type, using A100")
                gpu_type = GPUType.A100

            models.append(
                create_model_spec(
                    name=name,
                    model_id=model_id,
                    gpu_type=gpu_type,
                    gpu_count=gpu_count,
                    max_model_len=max_len,
                )
            )

        spec = DeploymentSpec(
            deployment=DeploymentMetadata(name=deployment_name),
            models=models,
        )
    else:
        # Non-interactive: create example spec
        from vllm_forge.model_spec import create_simple_spec

        spec = create_simple_spec(
            "my-llm-deployment",
            [
                ("llama-3b", "meta-llama/Llama-3.2-3B-Instruct"),
                ("mistral-7b", "mistralai/Mistral-7B-Instruct-v0.3"),
            ],
        )

    # Save to file
    spec.to_file(output_file)
    print(f"\n✅ Spec saved to: {output_file}")
    print(f"\nNext steps:")
    print(f"  1. Review and edit: {output_file}")
    print(f"  2. Validate: python -m vllm_forge.cli validate-spec {output_file}")
    print(f"  3. Deploy: modal deploy --spec {output_file}")


def list_spec_models(spec_file: str):
    """List all models in a spec file."""
    from vllm_forge.model_spec import DeploymentSpec

    spec = DeploymentSpec.from_file(spec_file)

    print(f"📦 Deployment: {spec.deployment.name}\n")
    print(f"Models ({len(spec.models)}):\n")

    for model in spec.models:
        print(f"  {model.name}")
        print(f"    Model ID: {model.model_id}")
        print(f"    GPU: {model.gpu.type.value} x{model.gpu.count}")
        print(f"    Context: {model.vllm.max_model_len}")
        print(
            f"    Scaling: {model.scaling.min_containers}-{model.scaling.max_containers} containers"
        )
        print()


def deploy_multi_from_spec(spec_file: str, run_deploy: bool = False):
    """Generate per-model specs from a multi-model YAML and (optionally) deploy.

    This reuses the single-model API entrypoint so each model gets its own Modal
    app / containers, while the original multi-model spec remains the source of
    truth.
    """

    from vllm_forge.spec_loader import (
        DeploymentSpec as YamlDeploymentSpec,
    )
    from vllm_forge.spec_loader import (
        VLLMForgeSpec,
        load_spec_from_yaml,
    )

    if not yaml:  # type: ignore[name-defined]
        print("❌ Error: pyyaml not installed. Install with: pip install pyyaml")
        sys.exit(1)

    import yaml as _yaml  # local alias to avoid confusion

    spec_path = pathlib.Path(spec_file)
    base_spec = load_spec_from_yaml(spec_path)

    print(f"\n🚀 Multi-model deploy from spec: {spec_file}\n")
    print(f"Deployment: {base_spec.deployment.name}")
    print(f"Models: {[m.name for m in base_spec.models]}\n")

    for model in base_spec.models:
        deployment_name = f"{base_spec.deployment.name}-{model.name}"
        single_spec = VLLMForgeSpec(
            deployment=YamlDeploymentSpec(
                name=deployment_name,
                description=base_spec.deployment.description,
                version=base_spec.deployment.version,
                tags=base_spec.deployment.tags,
            ),
            models=[model],
        )

        out_path = spec_path.with_name(f"{spec_path.stem}-{model.name}.yaml")
        with out_path.open("w") as f:
            _yaml.safe_dump(single_spec.model_dump(), f, sort_keys=False)

        print(f"  • Model {model.name}")
        print(f"    Spec: {out_path}")
        print(f"    Command: SPEC_FILE={out_path} modal deploy src/vllm_forge/api.py")

        if run_deploy:
            env = dict(os.environ)  # type: ignore[name-defined]
            env["SPEC_FILE"] = str(out_path)
            try:
                subprocess.run(
                    ["modal", "deploy", "src/vllm_forge/api.py"],
                    check=True,
                    env=env,
                )
            except subprocess.CalledProcessError as exc:
                print(f"    ❌ modal deploy failed for {model.name}: {exc}")

    if not run_deploy:
        print(
            "\nDone. Run the above commands to deploy each model "
            "(or re-run with --run to deploy automatically).\n"
        )


# ============================================================================
# MAIN CLI
# ============================================================================


def main():
    """Main CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="vllm-forge CLI tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List popular models
  python -m vllm_forge.cli list-models

  # Validate a model
  python -m vllm_forge.cli validate mistralai/Mistral-7B-Instruct-v0.3

  # Estimate GPU requirements
  python -m vllm_forge.cli estimate-gpu meta-llama/Llama-3.1-8B-Instruct --context 32768

  # Generate a deployment spec
  python -m vllm_forge.cli generate-spec specs/production.yaml

  # Validate a spec
  python -m vllm_forge.cli validate-spec specs/production.yaml

  # Estimate spec costs
  python -m vllm_forge.cli estimate-cost specs/production.yaml

  # List models in spec
  python -m vllm_forge.cli list-spec specs/production.yaml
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

    # Generate spec command
    gen_spec_parser = subparsers.add_parser(
        "generate-spec", help="Generate a deployment specification file"
    )
    gen_spec_parser.add_argument(
        "output", help="Output file path (e.g., specs/production.yaml)"
    )
    gen_spec_parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Generate example spec without prompts",
    )

    # Validate spec command
    validate_spec_parser = subparsers.add_parser(
        "validate-spec", help="Validate a deployment specification file"
    )
    validate_spec_parser.add_argument("spec_file", help="Path to spec file")

    # Estimate cost command
    estimate_cost_parser = subparsers.add_parser(
        "estimate-cost", help="Estimate deployment costs from spec"
    )
    estimate_cost_parser.add_argument("spec_file", help="Path to spec file")

    # List spec models command
    list_spec_parser = subparsers.add_parser(
        "list-spec", help="List models in a deployment spec"
    )
    list_spec_parser.add_argument("spec_file", help="Path to spec file")

    # Deploy multi-model spec as multiple single-model apps
    deploy_multi_parser = subparsers.add_parser(
        "deploy-multi",
        help=(
            "Generate per-model specs from a multi-model YAML and "
            "print or run modal deploy commands"
        ),
    )
    deploy_multi_parser.add_argument("spec_file", help="Path to multi-model spec")
    deploy_multi_parser.add_argument(
        "--run",
        action="store_true",
        help="Actually run modal deploy for each generated spec",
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

    elif args.command == "generate-spec":
        generate_spec(args.output, interactive=not args.non_interactive)

    elif args.command == "validate-spec":
        validate_spec(args.spec_file)

    elif args.command == "estimate-cost":
        estimate_spec_cost(args.spec_file)

    elif args.command == "list-spec":
        list_spec_models(args.spec_file)

    elif args.command == "deploy-multi":
        deploy_multi_from_spec(args.spec_file, run_deploy=args.run)


if __name__ == "__main__":
    main()
