from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
from uuid import uuid4
from datetime import datetime

from src.Environment import Environment

@dataclass
class Message:
    sender: str
    receiver: str
    content: Any
    timestamp: datetime = field(default_factory=datetime.utcnow)


class ComputationalAgent(ABC):
    """
    Abstract computational agent.
    Perceive -> Update state -> Decide -> Act
    """

    def __init__(self, name: str):
        self.id = str(uuid4())
        self.name = name

        # Internal state
        self.memory: List[Any] = []
        self.beliefs: Dict[str, Any] = {}
        self.goals: List[Any] = []
        self.knowledge: Dict[str, Any] = {}

        # Communication
        self.inbox: List[Message] = []
        self.outbox: List[Message] = []

        # Execution history
        self.history: List[Dict[str, Any]] = []

        self.running = False

    # -----------------------------------------------------
    # Perception
    # -----------------------------------------------------

    def perceive(self, observation: Any):
        self.memory.append(observation)
        self.update_state(observation)

    @abstractmethod
    def update_state(self, observation: Any):
        """Update beliefs/internal state."""

    # -----------------------------------------------------
    # Deliberation
    # -----------------------------------------------------

    @abstractmethod
    def decide(self) -> Any:
        """Choose next action."""

    def plan(self):
        """Optional planning step."""
        return None

    # -----------------------------------------------------
    # Action
    # -----------------------------------------------------

    @abstractmethod
    def act(self, action: Any):
        """Execute chosen action."""

    # -----------------------------------------------------
    # Learning
    # -----------------------------------------------------

    def learn(self, feedback: Any):
        """Optional adaptation."""
        pass

    # -----------------------------------------------------
    # Goals
    # -----------------------------------------------------

    def add_goal(self, goal):
        self.goals.append(goal)

    def remove_goal(self, goal):
        self.goals.remove(goal)

    # -----------------------------------------------------
    # Communication
    # -----------------------------------------------------

    def send(self, receiver: str, content: Any):
        self.outbox.append(
            Message(
                sender=self.id,
                receiver=receiver,
                content=content,
            )
        )

    def receive(self, message: Message):
        self.inbox.append(message)

    # -----------------------------------------------------
    # Utility
    # -----------------------------------------------------

    def step(self, observation=None):
        """
        One perception-decision-action cycle.
        """
        if observation is not None:
            self.perceive(observation)

        self.plan()
        action = self.decide()
        result = self.act(action)
        self.history.append(
            {
                "observation": observation,
                "action": action,
                "result": result,
            }
        )

        return result

    def run(self, environment : Environment) -> None:
        """
        Main execution loop.
        """
        self.running = True

        while self.running:
            observation = environment.observe()

            if observation is None:
                break

            self.step(observation)
