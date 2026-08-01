from .base import ComputationalAgent


class ThermostatAgent(ComputationalAgent):
    """A simple thermostat agent that tries to hit a target temperature."""

    def __init__(self, target_temp: float = 22):
        super().__init__("thermostat")
        self.target = target_temp
        self.current = None

    def update_state(self, observation) -> None:
        self.current = observation["observation"]

    def decide(self):
        if self.current is None:
            return "IDLE"
        if self.current < self.target:
            return "HEAT_ON"
        if self.current > self.target:
            return "COOL_ON"
        return "IDLE"

    def act(self, action):
        return action
