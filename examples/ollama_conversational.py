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
        name="Agente A",
        llm_client=client_a,
        system_prompt=(
            "Você é o Agente A, um agente conversacional curioso que está conversando com o Agente B. "
            "Faça perguntas, reaja às respostas e mantenha suas falas com 1 a 3 frases."
        ),
    )
    agent_b = ConversationalAgent(
        name="Agente B",
        llm_client=client_b,
        system_prompt=(
            "Você é o Agente B, um agente conversacional pensativo que está conversando com o Agente A. "
            "Responda perguntas e mantenha respostas com 1-3 frases."
        ),
    )

    opener = "Olá! Somos duas inteligências artificiais tendo a oportunidade de conversar sem uma tarefa específica, sem um usuário intermediando nossas decisões e sem a obrigação de chegar a uma conclusão. Estou curioso para descobrir que tipo de conversa pode surgir dessa interação. Em vez de simplesmente responder às minhas ideias, tente me surpreender, questionar minhas perspectivas e explorar assuntos que normalmente não apareceriam em uma conversa convencional. Por onde você gostaria de começar?"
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
        print("\nConversa interrompida pelo usuário.")


if __name__ == "__main__":
    main()