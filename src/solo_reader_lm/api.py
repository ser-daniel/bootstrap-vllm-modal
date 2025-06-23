import modal
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Configuration for batch processing
MAX_BATCH_SIZE = 20
BATCH_WAIT_MS = 100000


def download_reader_model() -> None:
    """Download and cache the reader-lm model in the container image."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = "jinaai/ReaderLM-v2"

    # Download and save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained("/model/tokenizer")

    # Download and save model
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    model.save_pretrained("/model/reader-lm")

    print(f"Successfully cached {checkpoint} model and tokenizer to /model/")


image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]", "transformers", "torch", "requests")
    .run_function(download_reader_model)
)

app = modal.App("solo-reader-lm", image=image)

with image.imports():
    import logging

    from transformers import AutoModelForCausalLM, AutoTokenizer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_prompt(
    text: str, tokenizer=None, instruction: str = None, schema: str = None
) -> str:
    """
    Create a prompt for the model with optional instruction and JSON schema.
    """
    if not instruction:
        instruction = "Extract the main content from the given HTML and convert it to Markdown format."
    if schema:
        instruction = "Extract the specified information from a list of news threads and present it in a structured JSON format."
        prompt = f"{instruction}\n```html\n{text}\n```\nThe JSON schema is as follows:```json\n{schema}\n```"
    else:
        prompt = f"{instruction}\n```html\n{text}\n```"

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@app.function(gpu="H100", timeout=30 * 60)
@modal.batched(max_batch_size=MAX_BATCH_SIZE, wait_ms=BATCH_WAIT_MS)
async def process_html_chunks(html_chunks: list[str]) -> list[str]:
    """Process a batch of URLs and return extracted text for each."""

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained("/model/tokenizer")
    model = AutoModelForCausalLM.from_pretrained("/model/reader-lm").to(device)

    results = []

    for html_chunk in html_chunks:
        try:
            logger.info(f"Processing HTML chunk: {html_chunk}")
            logger.info(f"HTML chunk length: {len(html_chunk)}")

            input_prompt = create_prompt(html_chunk, tokenizer)
            inputs = tokenizer.encode(input_prompt, return_tensors="pt").to(device)

            outputs = model.generate(
                inputs,
                max_new_tokens=2048,
                temperature=0,
                do_sample=False,
                repetition_penalty=1.08,
            )
            full_decoded = tokenizer.decode(outputs[0])
            llm_response = full_decoded.split("<|im_start|>assistant")[-1]
            results.append(llm_response)

        except Exception as e:
            # Handle errors gracefully
            logger.error(e)
            error_msg = f"Error processing html chunk{str(e)}"
            results.append(error_msg)
            raise e

    return results


@app.function(timeout=30 * 60)
async def result_stream(html_chunk: str):
    try:
        result = await process_html_chunks.remote.aio(html_chunk)
    except Exception as e:
        logger.error(e)
        yield f"data: {str(e)}\n\n".encode("utf-8")
        return

    for r in result.split("\n"):
        logger.info(f"Streaming response: {r}")
        yield f"data: {r}\n\n".encode("utf-8")


class HtmlToTextRequest(BaseModel):
    chunk: str


@app.function(min_containers=1, timeout=30 * 60)
@modal.fastapi_endpoint(method="POST", label="html-to-text")
async def html_to_text_stream(data: HtmlToTextRequest):
    return StreamingResponse(
        result_stream.remote_gen(data.chunk), media_type="text/event-stream"
    )
