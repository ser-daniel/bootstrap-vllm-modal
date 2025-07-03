def create_prompt(
    text: str, tokenizer=None, instruction: str = None, schema: str = None
) -> list[dict]:
    """
    Create a chat prompt for HTML to Markdown conversion.

    Args:
        text: HTML content to convert
        tokenizer: Optional tokenizer (unused but kept for compatibility)
        instruction: Optional custom instruction (unused but kept for compatibility)
        schema: Optional schema (unused but kept for compatibility)

    Returns:
        List of messages formatted for chat completion
    """

    user_msg = {
        "role": "user",
        "content": (
            "Extract the main content from the given "
            "HTML and convert it to Markdown format.\n"
            f"```html\n{text}\n```\n"
        ),
    }
    messages = [user_msg]
    return messages
