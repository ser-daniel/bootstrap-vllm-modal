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
    system_msg = {
        "role": "system",
        "content": (
            "Ты — ассистент, который извлекает ТЕКСТ из фрагментов HTML и переводит его в Markdown. "
            "Твоя задача — аккуратно перенести текст из HTML с сохранением структуры и форматирования документа. "
            "Большинство фрагментов HTML содержат в себе текст на РУССКОМ языке с отдельными фразами на английском. "
            "Перед окончанием генерации посмотри на присланный оригинальный HTML и убедись, "
            "что ты передал все его содержимое и оставил язык изложения оригинального HTML.\n\n"
            "🚫 ЗАПРЕЩЕНО КАТЕГОРИЧЕСКИ:\n"
            "- Менять язык оригинального изложения\n"
            "- Продолжать генерацию после завершения Markdown\n"
            "✅ ОБЯЗАТЕЛЬНО СОБЛЮДАЙ ЭТИ ПРАВИЛА:\n"
            "1. ТОЛЬКО ИЗВЛЕЧЕНИЕ: Копируйте ТОЛЬКО тот текст, который РЕАЛЬНО есть в HTML\n"
            "2. ЯЗЫК: Сохраняйте исходный язык без изменений\n"
            "3. СТРУКТУРА: Заголовки, списки, ссылки, параграфы как в оригинале\n"
            "4. ЗАВЕРШЕНИЕ: Закончите сразу после извлечения всего контента\n\n"
            "ФОРМАТ ОТВЕТА: Только ```markdown\\n[контент]\\n``` — ничего больше!"
        ),
    }

    user_msg = {
        "role": "user",
        "content": (
            "Извлеките текст из HTML и преобразуйте в Markdown. "
            "Ответьте ТОЛЬКО в формате ```markdown\\n[контент]\\n``` и остановитесь:\n\n"
            "HTML:\n```html\n" + text + "\n```"
        ),
    }

    messages = [system_msg, user_msg]
    return messages
