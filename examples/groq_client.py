import os
from pathlib import Path

from agent_basis import LLMConfig, GroqClient


def load_dotenv(path: Path | None = None) -> None:
    dotenv_path = path or Path(__file__).resolve().parents[1] / ".env"
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "=" in line:
            key, value = line.split("=", 1)
        elif ":" in line:
            key, value = line.split(":", 1)
        else:
            continue

        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env or your environment before running this example.")

    config = LLMConfig(model="llama-3.3-70b-versatile", api_key=api_key)
    client = GroqClient(config)

    response = client.chat([{"role": "user", "content": "Explain recursion in one sentence."}])
    print(response.text)
    print(f"Finish reason: {response.finish_reason}")

    for chunk in client.stream([{"role": "user", "content": "Count to 50."}]):
        print(chunk, end="", flush=True)


if __name__ == "__main__":
    main()
