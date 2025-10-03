import logging

from bs4 import BeautifulSoup, NavigableString, Tag

from bootstrap_modal_vllm.settings import defaults
from bootstrap_modal_vllm.tokens import count_tokens_rough

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def semantic_html_chunker(
    html_content: str,
    min_tokens: int = defaults.chunking.min_chunk_tokens,
    max_tokens: int = defaults.chunking.max_chunk_tokens,
    tokenizer=None,
) -> list[str]:
    """
    Chunk HTML content at semantic boundaries while maintaining valid HTML structure.

    Args:
        html_content: The HTML content to chunk
        min_tokens: Minimum tokens per chunk
        max_tokens: Maximum tokens per chunk
        tokenizer: Optional tokenizer for accurate token counting

    Returns:
        List of HTML chunks with valid structure
    """
    if not html_content.strip():
        return []

    # Parse HTML
    try:
        soup = BeautifulSoup(html_content, "lxml")
    except Exception as e:
        logger.warning(
            f"Failed to parse HTML with lxml, falling back to html.parser: {e}"
        )
        soup = BeautifulSoup(html_content, "html.parser")

    # If the content is small enough, return as-is
    total_tokens = count_tokens_rough(html_content)
    logger.debug(f"Original content: {total_tokens} tokens")

    if total_tokens <= max_tokens:
        logger.debug("Content fits in single chunk, returning as-is")
        return [html_content]

    chunks = []
    current_chunk_elements = []
    current_chunk_tokens = 0

    def add_current_chunk():
        """Add current chunk to chunks list if it has content."""
        if current_chunk_elements:
            # Create a new soup with the accumulated elements
            chunk_soup = BeautifulSoup("", "lxml")
            # Add html and body structure
            if not chunk_soup.html:
                chunk_soup.append(chunk_soup.new_tag("html"))
            if not chunk_soup.html.body:
                chunk_soup.html.append(chunk_soup.new_tag("body"))

            # Add all elements to the body
            for element in current_chunk_elements:
                try:
                    chunk_soup.html.body.append(element)
                except Exception as e:
                    logger.warning(f"Failed to add element to chunk: {e}")
                    # Try to add as string if element manipulation fails
                    chunk_soup.html.body.append(str(element))

            chunk_html = str(chunk_soup)
            # Clean up the HTML to remove unnecessary whitespace
            chunk_html = chunk_html.replace("\n\n", "\n").strip()

            chunks.append(chunk_html)
            logger.debug(f"Added chunk with {count_tokens_rough(chunk_html)} tokens")

            current_chunk_elements.clear()
            nonlocal current_chunk_tokens
            current_chunk_tokens = 0

    def process_element(element):
        """Process an element and decide whether to add it to current chunk or start new chunk."""
        nonlocal current_chunk_tokens

        if isinstance(element, NavigableString):
            # Skip empty text nodes
            if not str(element).strip():
                return

            # Handle text nodes
            text_tokens = count_tokens_rough(str(element))
            if (
                current_chunk_tokens + text_tokens > max_tokens
                and current_chunk_tokens >= min_tokens
            ):
                add_current_chunk()

            # Clone the text node for the new chunk
            current_chunk_elements.append(element.extract())
            current_chunk_tokens += text_tokens

        elif isinstance(element, Tag):
            # Handle HTML tags
            element_html = str(element)
            element_tokens = count_tokens_rough(element_html)

            # If single element is too large, we need to split it
            if element_tokens > max_tokens:
                logger.debug(f"Large element ({element_tokens} tokens): {element.name}")
                # Try to split at child element boundaries
                children = list(element.children)
                if children:
                    # Process children individually
                    tag_name = element.name
                    attrs = element.attrs

                    # Start a new container element
                    new_element = soup.new_tag(tag_name, **attrs)

                    for child in children:
                        child_html = str(child)
                        child_tokens = count_tokens_rough(child_html)

                        if (
                            current_chunk_tokens + child_tokens > max_tokens
                            and current_chunk_tokens >= min_tokens
                        ):
                            # Finish current container and start new chunk
                            if new_element.contents:
                                current_chunk_elements.append(new_element)
                            add_current_chunk()
                            new_element = soup.new_tag(tag_name, **attrs)

                        new_element.append(child.extract())
                        current_chunk_tokens += child_tokens

                    # Add the final container if it has content
                    if new_element.contents:
                        current_chunk_elements.append(new_element)
                else:
                    # Element has no children, add as-is even if large
                    logger.warning(
                        f"Large element with no children ({element_tokens} tokens): {element.name}"
                    )
                    if (
                        current_chunk_tokens + element_tokens > max_tokens
                        and current_chunk_tokens >= min_tokens
                    ):
                        add_current_chunk()

                    current_chunk_elements.append(element.extract())
                    current_chunk_tokens += element_tokens
            else:
                # Normal case - element fits within limits
                if (
                    current_chunk_tokens + element_tokens > max_tokens
                    and current_chunk_tokens >= min_tokens
                ):
                    add_current_chunk()

                current_chunk_elements.append(element.extract())
                current_chunk_tokens += element_tokens

    # Process all top-level elements in the body
    body = soup.body if soup.body else soup
    elements = list(body.children)

    for element in elements:
        process_element(element)

    # Add any remaining elements as final chunk
    add_current_chunk()

    # If no chunks were created, return original content
    if not chunks:
        logger.warning("No chunks created, returning original content")
        chunks = [html_content]

    logger.info(f"Chunked {total_tokens} tokens into {len(chunks)} chunks")
    return chunks
