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
            "Вы — эксперт по точному извлечению текста из HTML и преобразованию его в Markdown. "
            "Ваша задача — предельно аккуратно перенести исходный текст, сохраняя все символы и структуру.\n\n"
            "🚫 ЗАПРЕЩЕНО КАТЕГОРИЧЕСКИ:\n"
            "- Добавлять текст, которого НЕТ в исходном HTML\n"
            "- Генерировать любой контент от себя\n"
            "- Переводить на другие языки\n"
            "- Продолжать генерацию после завершения Markdown\n"
            "- Создавать длинные тексты, если HTML короткий\n\n"
            "✅ ОБЯЗАТЕЛЬНО:\n"
            "1. ТОЛЬКО ИЗВЛЕЧЕНИЕ: Копируйте ТОЛЬКО тот текст, который РЕАЛЬНО есть в HTML\n"
            "2. ТОЧНОСТЬ: Каждый символ должен соответствовать оригиналу\n"
            "3. КРАТКОСТЬ: Если HTML содержит мало текста, Markdown должен быть коротким\n"
            "4. ЯЗЫК: Сохраняйте исходный язык без изменений\n"
            "5. РУБЛИ: 'руб.' и 'рублей' → '₽'\n"
            "6. СТРУКТУРА: Заголовки, списки, ссылки, параграфы как в оригинале\n"
            "7. ЗАВЕРШЕНИЕ: Закончите сразу после извлечения всего контента\n\n"
            "ФОРМАТ ОТВЕТА: Только ```markdown\\n[контент]\\n``` — ничего больше!"
        ),
    }

    few_shot = [
        # Простое извлечение с заменой рублей
        {"role": "user", "content": "HTML:\n```html\n<div>Цена: 1 234 руб.</div>\n```"},
        {"role": "assistant", "content": "```markdown\nЦена: 1 234 ₽\n```"},
        # Структурированный контент
        {
            "role": "user",
            "content": "HTML:\n```html\n<h2>Требования</h2>\n<ul><li>Паспорт РФ</li><li>СНИЛС</li></ul>\n```",
        },
        {
            "role": "assistant",
            "content": "```markdown\n## Требования\n\n- Паспорт РФ\n- СНИЛС\n```",
        },
        # Ссылки и форматирование
        {
            "role": "user",
            "content": 'HTML:\n```html\n<p>Подробности на <a href="https://site.ru">сайте</a></p>\n```',
        },
        {
            "role": "assistant",
            "content": "```markdown\nПодробности на [сайте](https://site.ru)\n```",
        },
        # Важное форматирование
        {
            "role": "user",
            "content": "HTML:\n```html\n<p><strong>Важно:</strong> Срок 30 дней</p>\n```",
        },
        {
            "role": "assistant",
            "content": "```markdown\n**Важно:** Срок 30 дней\n```",
        },
        # Пример с пустым/минимальным контентом
        {
            "role": "user",
            "content": "HTML:\n```html\n<div class='empty'></div>\n```",
        },
        {"role": "assistant", "content": "```markdown\n\n```"},
        # Пример остановки после контента
        {
            "role": "user",
            "content": "HTML:\n```html\n<h1>Заголовок</h1><p>Текст параграфа.</p>\n```",
        },
        {
            "role": "assistant",
            "content": "```markdown\n# Заголовок\n\nТекст параграфа.\n```",
        },
    ]

    user_msg = {
        "role": "user",
        "content": (
            "Извлеките текст из HTML и преобразуйте в Markdown. "
            "Ответьте ТОЛЬКО в формате ```markdown\\n[контент]\\n``` и остановитесь:\n\n"
            "HTML:\n```html\n" + text + "\n```"
        ),
    }

    messages = [system_msg] + few_shot + [user_msg]
    return messages
