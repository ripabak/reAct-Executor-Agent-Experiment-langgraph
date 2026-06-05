import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    OPENROUTER_APP_NAME: str = os.getenv("OPENROUTER_APP_NAME", "react-agent-experiment")
    MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "3"))
