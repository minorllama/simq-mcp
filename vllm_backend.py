"""Connect PydanticAI and LangChain to a locally served Qwen model."""
import os

from langchain_openai import ChatOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def create_models(model: str | None = None) -> tuple[OpenAIChatModel, ChatOpenAI]:
    """Build the planner and summarizer for the same vLLM chat endpoint."""
    model = model or DEFAULT_MODEL
    base_url = os.environ.get("VLLM_BASE_URL") or DEFAULT_BASE_URL
    api_key = os.environ.get("VLLM_API_KEY") or "local"

    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    planner = OpenAIChatModel(model, provider=provider, settings={"temperature": 0.0})
    summarizer = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        timeout=60,
        use_responses_api=False,
    )
    return planner, summarizer
