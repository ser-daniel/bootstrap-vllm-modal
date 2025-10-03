#!/usr/bin/env python3
"""
Usage examples for bootstrap-modal-vllm API.

This script demonstrates how to use the deployed Modal endpoints
for various text generation tasks.

Prerequisites:
1. Deploy the Modal app: modal deploy src/bootstrap_modal_vllm/api.py
2. Get your endpoint URL from Modal dashboard
3. Update the BASE_URL below with your actual endpoint
"""

import json
import requests
from typing import List, Dict


# ============================================================================
# CONFIGURATION
# ============================================================================

# Replace with your actual Modal endpoint URL
BASE_URL = "https://your-username--bootstrap-modal-vllm"

# Endpoint URLs
GENERATE_URL = f"{BASE_URL}-generate.modal.run"
STREAM_URL = f"{BASE_URL}-generate-stream.modal.run"
BATCH_URL = f"{BASE_URL}-generate-batch.modal.run"


# ============================================================================
# BASIC EXAMPLES
# ============================================================================


def simple_generation():
    """Simple text generation with a single prompt."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Simple Generation")
    print("=" * 70)

    payload = {
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 100,
        "temperature": 0.7,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n📝 Generated text:\n{result['text']}")
    print(
        f"\n📊 Stats: {result['tokens']} tokens generated, {result['prompt_tokens']} prompt tokens"
    )


def chat_conversation():
    """Multi-turn conversation with context."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Chat Conversation")
    print("=" * 70)

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful Python programming tutor.",
            },
            {"role": "user", "content": "How do I read a file in Python?"},
            {
                "role": "assistant",
                "content": "You can read a file using the open() function...",
            },
            {"role": "user", "content": "What about writing to a file?"},
        ],
        "max_tokens": 200,
        "temperature": 0.7,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n💬 Assistant response:\n{result['text']}")


def streaming_generation():
    """Stream text as it's generated."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Streaming Generation")
    print("=" * 70)

    payload = {
        "messages": [{"role": "user", "content": "Write a short poem about coding"}],
        "temperature": 0.9,
        "max_tokens": 150,
    }

    print("\n📖 Streaming response:\n")
    response = requests.post(STREAM_URL, json=payload, stream=True)

    for line in response.iter_lines():
        if line:
            decoded = line.decode("utf-8")
            if decoded.startswith("data: "):
                data = decoded[6:]  # Remove 'data: ' prefix
                if data == "[DONE]":
                    print("\n\n✅ Stream complete")
                    break
                try:
                    chunk = json.loads(data)
                    print(chunk.get("text", ""), end="", flush=True)
                except json.JSONDecodeError:
                    pass


def batch_generation():
    """Process multiple prompts in parallel."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Batch Generation")
    print("=" * 70)

    payload = {
        "requests": [
            {
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "max_tokens": 50,
            },
            {
                "messages": [
                    {"role": "user", "content": "What is the speed of light?"}
                ],
                "max_tokens": 50,
            },
            {
                "messages": [
                    {"role": "user", "content": "Who wrote Romeo and Juliet?"}
                ],
                "max_tokens": 50,
            },
        ]
    }

    response = requests.post(BATCH_URL, json=payload)
    result = response.json()

    print(f"\n📦 Processed {len(result['responses'])} requests:\n")
    for i, resp in enumerate(result["responses"], 1):
        print(f"{i}. {resp['text'][:100]}...")


def raw_prompt_generation():
    """Use raw prompt instead of chat messages."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Raw Prompt")
    print("=" * 70)

    payload = {
        "prompt": "Complete this sentence: The quick brown fox",
        "max_tokens": 50,
        "temperature": 0.8,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n📝 Completion:\n{result['text']}")


# ============================================================================
# USE CASE EXAMPLES
# ============================================================================


def use_case_summarization():
    """Summarize a long text."""
    print("\n" + "=" * 70)
    print("USE CASE: Text Summarization")
    print("=" * 70)

    long_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to
    the natural intelligence displayed by humans and animals. Leading AI textbooks define
    the field as the study of "intelligent agents": any device that perceives its environment
    and takes actions that maximize its chance of successfully achieving its goals.
    Colloquially, the term "artificial intelligence" is often used to describe machines
    (or computers) that mimic "cognitive" functions that humans associate with the human
    mind, such as "learning" and "problem solving".
    """

    payload = {
        "messages": [
            {
                "role": "user",
                "content": f"Summarize this text in one sentence:\n\n{long_text}",
            }
        ],
        "max_tokens": 100,
        "temperature": 0.3,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n📄 Summary:\n{result['text']}")


def use_case_code_generation():
    """Generate code based on description."""
    print("\n" + "=" * 70)
    print("USE CASE: Code Generation")
    print("=" * 70)

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are an expert Python programmer. Provide clean, documented code.",
            },
            {
                "role": "user",
                "content": "Write a Python function to calculate the Fibonacci sequence up to n terms.",
            },
        ],
        "max_tokens": 300,
        "temperature": 0.2,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n💻 Generated code:\n{result['text']}")


def use_case_translation():
    """Translate text between languages."""
    print("\n" + "=" * 70)
    print("USE CASE: Translation")
    print("=" * 70)

    payload = {
        "messages": [
            {
                "role": "user",
                "content": "Translate to Spanish: Hello, how are you today?",
            }
        ],
        "max_tokens": 50,
        "temperature": 0.3,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n🌐 Translation:\n{result['text']}")


def use_case_sentiment_analysis():
    """Analyze sentiment of text."""
    print("\n" + "=" * 70)
    print("USE CASE: Sentiment Analysis")
    print("=" * 70)

    texts = [
        "I absolutely love this product! Best purchase ever!",
        "This is terrible. Complete waste of money.",
        "It's okay, nothing special but does the job.",
    ]

    requests_list = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Analyze the sentiment (positive/negative/neutral): {text}",
                }
            ],
            "max_tokens": 20,
            "temperature": 0.1,
        }
        for text in texts
    ]

    payload = {"requests": requests_list}

    response = requests.post(BATCH_URL, json=payload)
    result = response.json()

    print("\n😊 Sentiment Analysis Results:\n")
    for text, resp in zip(texts, result["responses"]):
        print(f"Text: {text[:50]}...")
        print(f"Sentiment: {resp['text']}\n")


def use_case_question_answering():
    """Answer questions based on context."""
    print("\n" + "=" * 70)
    print("USE CASE: Question Answering with Context")
    print("=" * 70)

    context = """
    The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.
    It is named after the engineer Gustave Eiffel, whose company designed and built the tower.
    Constructed from 1887 to 1889, it was initially criticized by some of France's leading
    artists and intellectuals for its design, but it has become a global cultural icon of
    France and one of the most recognizable structures in the world. The tower is 330 metres
    (1,083 ft) tall.
    """

    payload = {
        "messages": [
            {
                "role": "user",
                "content": f"Context: {context}\n\nQuestion: How tall is the Eiffel Tower?\n\nAnswer:",
            }
        ],
        "max_tokens": 50,
        "temperature": 0.1,
    }

    response = requests.post(GENERATE_URL, json=payload)
    result = response.json()

    print(f"\n❓ Answer:\n{result['text']}")


# ============================================================================
# ADVANCED EXAMPLES
# ============================================================================


def advanced_custom_parameters():
    """Fine-tune generation with custom parameters."""
    print("\n" + "=" * 70)
    print("ADVANCED: Custom Sampling Parameters")
    print("=" * 70)

    # More deterministic (good for factual tasks)
    deterministic_payload = {
        "messages": [{"role": "user", "content": "What is the atomic number of gold?"}],
        "temperature": 0.1,
        "top_p": 0.95,
        "top_k": 10,
        "repetition_penalty": 1.0,
        "max_tokens": 50,
    }

    # More creative (good for creative writing)
    creative_payload = {
        "messages": [
            {"role": "user", "content": "Write the opening line of a sci-fi novel"}
        ],
        "temperature": 1.2,
        "top_p": 0.95,
        "top_k": 100,
        "repetition_penalty": 1.1,
        "max_tokens": 100,
    }

    print("\n🎯 Deterministic (temp=0.1):")
    resp1 = requests.post(GENERATE_URL, json=deterministic_payload)
    print(resp1.json()["text"])

    print("\n🎨 Creative (temp=1.2):")
    resp2 = requests.post(GENERATE_URL, json=creative_payload)
    print(resp2.json()["text"])


def advanced_error_handling():
    """Proper error handling for production use."""
    print("\n" + "=" * 70)
    print("ADVANCED: Error Handling")
    print("=" * 70)

    payload = {
        "messages": [{"role": "user", "content": "Test request"}],
        "max_tokens": 50,
    }

    try:
        response = requests.post(GENERATE_URL, json=payload, timeout=30)
        response.raise_for_status()  # Raise exception for 4xx/5xx status codes

        result = response.json()
        print(f"\n✅ Success: {result['text'][:50]}...")

    except requests.exceptions.Timeout:
        print("\n❌ Error: Request timed out")
    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to server")
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ HTTP Error: {e}")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")


# ============================================================================
# MAIN
# ============================================================================


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("bootstrap-modal-vllm Usage Examples")
    print("=" * 70)
    print(f"\nBase URL: {BASE_URL}")
    print("\n⚠️  Make sure to update BASE_URL with your actual Modal endpoint!")

    examples = [
        (
            "Basic Examples",
            [
                ("Simple Generation", simple_generation),
                ("Chat Conversation", chat_conversation),
                ("Streaming", streaming_generation),
                ("Batch Processing", batch_generation),
                ("Raw Prompt", raw_prompt_generation),
            ],
        ),
        (
            "Use Case Examples",
            [
                ("Summarization", use_case_summarization),
                ("Code Generation", use_case_code_generation),
                ("Translation", use_case_translation),
                ("Sentiment Analysis", use_case_sentiment_analysis),
                ("Q&A", use_case_question_answering),
            ],
        ),
        (
            "Advanced Examples",
            [
                ("Custom Parameters", advanced_custom_parameters),
                ("Error Handling", advanced_error_handling),
            ],
        ),
    ]

    for section_name, section_examples in examples:
        print(f"\n\n{'=' * 70}")
        print(f"{section_name}")
        print("=" * 70)

        for name, func in section_examples:
            try:
                func()
            except Exception as e:
                print(f"\n❌ Error running {name}: {e}")

            input("\n⏎ Press Enter to continue to next example...")


if __name__ == "__main__":
    # Check if BASE_URL is still placeholder
    if "your-username" in BASE_URL:
        print(
            "\n⚠️  WARNING: Please update BASE_URL in this script with your actual Modal endpoint!"
        )
        print("Deploy with: modal deploy src/bootstrap_modal_vllm/api.py")
        print("Then get your endpoint URL from the Modal dashboard.\n")
        exit(1)

    main()
