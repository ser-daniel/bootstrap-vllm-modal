from typing import Any


def count_tokens_rough(text: str) -> int:
    """
    Rough token estimation - more accurate for ReaderLM models.
    Based on empirical testing, approximately 1 token per 3.5 characters for typical HTML/text content.
    """
    return int(len(text) / 3.5)


async def count_tokens_accurate(prompt: list[dict[str, Any]], tokenizer) -> int:
    """
    Accurate token count using the actual tokenizer.
    """
    prompt_text = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    tokens = tokenizer.encode(prompt_text)
    return len(tokens)
