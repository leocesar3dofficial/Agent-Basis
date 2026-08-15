import subprocess
import sys

from agent_basis import LLMConfig, OllamaClient
from agent_basis.agents.conversational import ConversationalAgent


def main() -> None:
    subprocess.run("cls" if sys.platform == "win32" else "clear", shell=True)
    
    config = LLMConfig(
        model="ministral-3:8b",
        api_key="",
        think=False,
    )

    # separate client instances (separate requests.Session), same local Ollama
    client_a = OllamaClient(config)
    client_b = OllamaClient(config)

    agent_a = ConversationalAgent(
        name="Agent A",
        llm_client=client_a,
        system_prompt=(
            "You are Agent A, a curious conversational agent talking to Agent B. "
            "Ask questions, react to answers, and keep replies to 1-3 sentences."
        ),
    )
    agent_b = ConversationalAgent(
        name="Agent B",
        llm_client=client_b,
        system_prompt=(
            "You are Agent B, a thoughtful conversational agent talking to Agent A. "
            "Answer questions and keep replies to 1-3 sentences."
        ),
    )

    opener = "Hello! Do you know about the PC game named Kenshi?"
    print(f"{agent_a.name}: {opener}\n")
    # seed agent_a's own history so it stays consistent once B replies to it
    agent_a.conversation.append({"role": "assistant", "content": opener})

    utterance = opener
    speaker, listener = agent_b, agent_a  # B responds to A's opener first

    try:
        while True:
            reply = speaker.step(utterance)
            print(f"{speaker.name}: {reply}\n")
            utterance = reply
            speaker, listener = listener, speaker
    except KeyboardInterrupt:
        print("\nConversation stopped by user.")


if __name__ == "__main__":
    main()