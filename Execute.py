from pprint import pprint
from src.BaseLLMClient import LLMConfig
from src.GroqClient import GroqClient
from src.OllamaClient import OllamaClient
from src.ThermostatAgent import ThermostatAgent
from src.Environment import Environment


# -----------------------------------------------------
# Agent-Environment Interaction Example
# -----------------------------------------------------

# agent = ThermostatAgent(target_temp=22)
# env = Environment([18, 20, 22, 24, 21])
# agent.run(env)
# pprint(agent.history)


# -----------------------------------------------------
# Ollama Client Example
# -----------------------------------------------------

config = LLMConfig(
    model="granite4.1:8b",
    api_key="",  # Ollama doesn't need one, but LLMConfig requires the field
)
client = OllamaClient(config)
response = client.chat([{"role": "user", "content": "Explain recursion in one sentence."}])
print(response.text)
print(f"Finish reason: {response.finish_reason}")
print(f"Input tokens: {response.input_tokens}, Output tokens: {response.output_tokens}")

for chunk in client.stream([{"role": "user", "content": "Count to 50."}]):
    print(chunk, end="", flush=True)


# -----------------------------------------------------
# Groq Client Example
# -----------------------------------------------------

# config = LLMConfig(
#     model="llama-3.3-70b-versatile",
#     api_key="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",  # from https://console.groq.com/keys
# )
# client = GroqClient(config)

# response = client.chat([{"role": "user", "content": "Explain recursion in one sentence."}])
# print(response.text)
# print(f"Finish reason: {response.finish_reason}")

# for chunk in client.stream([{"role": "user", "content": "Count to 50."}]):
#     print(chunk, end="", flush=True)