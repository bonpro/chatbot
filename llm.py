import os


def provider() -> str:
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "fallback"


def model_name() -> str:
    prov = provider()
    if prov == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if prov == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return "template"