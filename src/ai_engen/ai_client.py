import os
from dotenv import load_dotenv
from openai import OpenAI


MODEL = ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-bolt-e4b"]


def create_ai_client(api_key: str | None = None) -> OpenAI:
    """Create the configured NVIDIA-backed OpenAI client."""
    load_dotenv()
    key = api_key or os.getenv("NVIDIA_API_KEY")
    if not key:
        raise ValueError("NVIDIA_API_KEY is missing")
    return OpenAI(
        api_key=key,
        base_url="https://integrate.api.nvidia.com/v1",
        timeout=10,
    )



