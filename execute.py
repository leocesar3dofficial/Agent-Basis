from examples.agent_environment import main as run_agent_environment
from examples.groq_client import main as run_groq_client
from examples.ollama_client import main as run_ollama_client


if __name__ == "__main__":
    print("Running agent-environment example...")
    run_agent_environment()

    print("\nRunning Groq client example...")
    run_groq_client()

    print("\nRunning Ollama client example...")
    run_ollama_client()

