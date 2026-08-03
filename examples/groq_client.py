
import os

from agent_basis import LLMConfig, GroqClient
from agent_basis.utils import Utils


def main() -> None:
    Utils.load_dotenv()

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
