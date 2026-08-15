from agent_basis import LLMConfig, OllamaClient


def main() -> None:
    config = LLMConfig(
        model="gemma4:e2b",
        api_key="",
        think=False,
    )
    client = OllamaClient(config)

    response = client.chat([{"role": "user", "content": "Explain recursion in one sentence."}])
    print(response.text)
    print(f"Finish reason: {response.finish_reason}")
    print(f"Input tokens: {response.input_tokens}, Output tokens: {response.output_tokens}")

    for chunk in client.stream([{"role": "user", "content": "Count to 50."}]):
        print(chunk, end="", flush=True)


if __name__ == "__main__":
    main()
