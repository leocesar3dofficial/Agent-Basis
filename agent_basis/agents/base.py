from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List
from uuid import uuid4

from ..environment import Environment


@dataclass
class Message:
    sender: str
    receiver: str
    content: Any
    timestamp: datetime = field(default_factory=datetime.utcnow)


class ComputationalAgent(ABC):
    """Abstract computational agent with perception, deliberation, action, and memory."""

    def __init__(self, name: str):
        self.id = str(uuid4())
        self.name = name

        self.memory: List[Any] = []
        self.beliefs: Dict[str, Any] = {}
        self.goals: List[Any] = []
        self.knowledge: Dict[str, Any] = {}

        self.inbox: List[Message] = []
        self.outbox: List[Message] = []

        self.history: List[Dict[str, Any]] = []
        self.running = False

    def perceive(self, observation: Any) -> None:
        self.memory.append(observation)
        self.update_state(observation)

    @abstractmethod
    def update_state(self, observation: Any) -> None:
        """Update beliefs/internal state."""

    @abstractmethod
    def decide(self) -> Any:
        """Choose the next action."""

    def plan(self) -> Any:
        """Optional planning step."""
        return None

    @abstractmethod
    def act(self, action: Any) -> Any:
        """Execute the chosen action."""

    def learn(self, feedback: Any) -> None:
        """Optional adaptation."""

    def add_goal(self, goal: Any) -> None:
        self.goals.append(goal)

    def remove_goal(self, goal: Any) -> None:
        self.goals.remove(goal)

    def send(self, receiver: str, content: Any) -> None:
        self.outbox.append(
            Message(
                sender=self.id,
                receiver=receiver,
                content=content,
            )
        )

    def receive(self, message: Message) -> None:
        self.inbox.append(message)

    def step(self, observation: Any = None) -> Any:
        """Run one perception-decision-action cycle."""
        if observation is not None:
            self.perceive(observation)

        self.plan()
        action = self.decide()
        result = self.act(action)
        self.history.append({"observation": observation, "action": action, "result": result})
        return result

    def run(self, environment: Environment) -> None:
        """Run the main execution loop until the environment is exhausted."""
        self.running = True

        while self.running:
            observation = environment.observe()

            if observation is None:
                self.running = False
                break

            self.step(observation)
