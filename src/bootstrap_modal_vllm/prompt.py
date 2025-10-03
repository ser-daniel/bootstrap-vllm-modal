"""
Prompt formatting utilities for different use cases.

This module provides flexible prompt templates that can be customized
for your specific task. Modify these functions or create new ones
based on your needs.
"""

from bootstrap_modal_vllm.settings import defaults


def create_chat_prompt(
    user_message: str,
    system_message: str | None = None,
    conversation_history: list[dict] | None = None,
) -> list[dict]:
    """
    Create a chat prompt with optional conversation history.

    Args:
        user_message: The user's message
        system_message: Optional system message (uses default if None)
        conversation_history: Optional list of previous messages

    Returns:
        List of messages formatted for chat completion

    Example:
        >>> create_chat_prompt("What is Python?")
        [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "What is Python?"}
        ]
    """
    messages = []

    # Add system message
    system = system_message or defaults.prompt.system_message
    if system:
        messages.append({"role": "system", "content": system})

    # Add conversation history if provided
    if conversation_history:
        messages.extend(conversation_history)

    # Add current user message
    messages.append({"role": "user", "content": user_message})

    return messages


def create_simple_prompt(text: str, instruction: str | None = None) -> list[dict]:
    """
    Create a simple prompt with optional instruction.

    Args:
        text: The main text/input
        instruction: Optional instruction to prepend

    Returns:
        List of messages for completion

    Example:
        >>> create_simple_prompt("Hello", "Translate to Spanish:")
        [{"role": "user", "content": "Translate to Spanish:\nHello"}]
    """
    if instruction:
        content = f"{instruction}\n{text}"
    else:
        content = text

    return [{"role": "user", "content": content}]


def create_summarization_prompt(text: str, max_length: str = "concise") -> list[dict]:
    """
    Create a prompt for text summarization.

    Args:
        text: Text to summarize
        max_length: 'concise', 'short', 'medium', or 'detailed'

    Returns:
        List of messages for summarization

    Example:
        >>> create_summarization_prompt("Long article...", "concise")
    """
    length_instructions = {
        "concise": "in 1-2 sentences",
        "short": "in a short paragraph",
        "medium": "in 2-3 paragraphs",
        "detailed": "with key details preserved",
    }

    instruction = length_instructions.get(max_length, "concisely")

    return [
        {
            "role": "user",
            "content": f"Summarize the following text {instruction}:\n\n{text}",
        }
    ]


def create_code_generation_prompt(
    description: str, language: str | None = None, context: str | None = None
) -> list[dict]:
    """
    Create a prompt for code generation.

    Args:
        description: Description of what code to generate
        language: Programming language (optional)
        context: Additional context or requirements (optional)

    Returns:
        List of messages for code generation

    Example:
        >>> create_code_generation_prompt(
        ...     "Sort a list of numbers",
        ...     language="python"
        ... )
    """
    messages = [
        {
            "role": "system",
            "content": "You are an expert programmer. Provide clean, efficient, well-documented code.",
        }
    ]

    content_parts = []
    if context:
        content_parts.append(f"Context: {context}\n")

    if language:
        content_parts.append(
            f"Write {language} code to: {description}\n\nProvide only the code without explanation."
        )
    else:
        content_parts.append(
            f"Write code to: {description}\n\nProvide only the code without explanation."
        )

    messages.append({"role": "user", "content": "\n".join(content_parts)})

    return messages


def create_qa_prompt(question: str, context: str | None = None) -> list[dict]:
    """
    Create a prompt for question answering.

    Args:
        question: The question to answer
        context: Optional context to answer from

    Returns:
        List of messages for QA

    Example:
        >>> create_qa_prompt(
        ...     "What is photosynthesis?",
        ...     context="Biology textbook content..."
        ... )
    """
    if context:
        content = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    else:
        content = question

    return [{"role": "user", "content": content}]


def create_extraction_prompt(
    text: str, extraction_type: str = "entities", schema: str | None = None
) -> list[dict]:
    """
    Create a prompt for information extraction.

    Args:
        text: Text to extract from
        extraction_type: Type of extraction ('entities', 'facts', 'dates', etc.)
        schema: Optional schema or format for extraction

    Returns:
        List of messages for extraction

    Example:
        >>> create_extraction_prompt(
        ...     "Apple Inc. was founded in 1976 by Steve Jobs.",
        ...     extraction_type="entities"
        ... )
    """
    instructions = {
        "entities": "Extract all named entities (people, organizations, locations)",
        "facts": "Extract key facts and information",
        "dates": "Extract all dates and temporal information",
        "numbers": "Extract all numerical data",
        "keywords": "Extract important keywords and phrases",
    }

    instruction = instructions.get(extraction_type, f"Extract {extraction_type}")

    content = f"{instruction} from the following text:\n\n{text}"

    if schema:
        content += f"\n\nFormat the output as:\n{schema}"

    return [{"role": "user", "content": content}]


def create_translation_prompt(
    text: str, source_lang: str | None = None, target_lang: str = "English"
) -> list[dict]:
    """
    Create a prompt for translation.

    Args:
        text: Text to translate
        source_lang: Source language (optional, auto-detect if None)
        target_lang: Target language

    Returns:
        List of messages for translation

    Example:
        >>> create_translation_prompt(
        ...     "Bonjour le monde",
        ...     source_lang="French",
        ...     target_lang="English"
        ... )
    """
    if source_lang:
        content = f"Translate the following text from {source_lang} to {target_lang}:\n\n{text}"
    else:
        content = f"Translate the following text to {target_lang}:\n\n{text}"

    return [{"role": "user", "content": content}]


def create_classification_prompt(
    text: str, categories: list[str], multi_label: bool = False
) -> list[dict]:
    """
    Create a prompt for text classification.

    Args:
        text: Text to classify
        categories: List of possible categories
        multi_label: Whether multiple categories can apply

    Returns:
        List of messages for classification

    Example:
        >>> create_classification_prompt(
        ...     "I love this product!",
        ...     categories=["positive", "negative", "neutral"]
        ... )
    """
    categories_str = ", ".join(categories)

    if multi_label:
        instruction = f"Classify the following text into one or more of these categories: {categories_str}"
    else:
        instruction = f"Classify the following text into one of these categories: {categories_str}"

    content = f"{instruction}\n\nText: {text}\n\nCategory:"

    return [{"role": "user", "content": content}]


# ============================================================================
# SPECIALIZED TEMPLATES (can be removed if not needed)
# ============================================================================


def create_html_to_markdown_prompt(html_content: str) -> list[dict]:
    """
    Create a prompt for HTML to Markdown conversion.

    This is an example specialized use case (web scraping, document processing).
    Can be removed if not needed for your application.

    Args:
        html_content: HTML content to convert

    Returns:
        List of messages for HTML conversion
    """
    return [
        {
            "role": "user",
            "content": (
                "Extract the main content from the given "
                "HTML and convert it to Markdown format.\n"
                f"```html\n{html_content}\n```\n"
            ),
        }
    ]


def create_sentiment_analysis_prompt(text: str) -> list[dict]:
    """
    Create a prompt for sentiment analysis.

    Args:
        text: Text to analyze

    Returns:
        List of messages for sentiment analysis
    """
    return [
        {
            "role": "user",
            "content": f"Analyze the sentiment of the following text and respond with only 'positive', 'negative', or 'neutral':\n\n{text}",
        }
    ]


def create_instruction_following_prompt(
    instruction: str, input_text: str
) -> list[dict]:
    """
    Create a prompt for instruction-following models.

    Args:
        instruction: The instruction to follow
        input_text: The input to process

    Returns:
        List of messages for instruction following

    Example:
        >>> create_instruction_following_prompt(
        ...     "Rewrite in formal tone",
        ...     "hey what's up"
        ... )
    """
    return [
        {
            "role": "user",
            "content": f"Instruction: {instruction}\n\nInput: {input_text}\n\nOutput:",
        }
    ]


# ============================================================================
# GENERIC TEMPLATE FUNCTION
# ============================================================================


def create_prompt(
    text: str,
    template: str = "simple",
    **kwargs,
) -> list[dict]:
    """
    Generic prompt creation function that routes to specific templates.

    Args:
        text: The main text/input
        template: Template type ('simple', 'chat', 'summarize', 'code', 'qa', etc.)
        **kwargs: Additional arguments for the specific template

    Returns:
        List of messages for completion

    Example:
        >>> create_prompt("Hello", template="simple")
        >>> create_prompt("Long text...", template="summarize", max_length="concise")
        >>> create_prompt("Sort array", template="code", language="python")
    """
    templates = {
        "simple": lambda t, **kw: create_simple_prompt(t, **kw),
        "chat": lambda t, **kw: create_chat_prompt(t, **kw),
        "summarize": lambda t, **kw: create_summarization_prompt(t, **kw),
        "code": lambda t, **kw: create_code_generation_prompt(t, **kw),
        "qa": lambda t, **kw: create_qa_prompt(t, **kw),
        "extract": lambda t, **kw: create_extraction_prompt(t, **kw),
        "translate": lambda t, **kw: create_translation_prompt(t, **kw),
        "classify": lambda t, **kw: create_classification_prompt(t, **kw),
        "html_to_markdown": lambda t, **kw: create_html_to_markdown_prompt(t),
        "sentiment": lambda t, **kw: create_sentiment_analysis_prompt(t),
    }

    template_func = templates.get(template, create_simple_prompt)
    return template_func(text, **kwargs)
