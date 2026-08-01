from src.ComputationalAgent import ComputationalAgent


class ThermostatAgent(ComputationalAgent):
    def __init__(self, target_temp=22):
        super().__init__("thermostat")
        self.target = target_temp
        self.current = None

    def update_state(self, observation):
        self.current = observation["temperature"]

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