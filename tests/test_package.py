import unittest

from agent_basis import Environment, ThermostatAgent
from agent_basis.llm import LLMConfig


class PackageApiTests(unittest.TestCase):
    def test_environment_yields_observations_until_exhausted(self) -> None:
        env = Environment([10, 20])

        self.assertEqual(env.observe(), {"observation": 10})
        self.assertEqual(env.observe(), {"observation": 20})
        self.assertIsNone(env.observe())

    def test_thermostat_agent_decides_expected_actions(self) -> None:
        agent = ThermostatAgent(target_temp=22)

        agent.perceive({"observation": 18})
        self.assertEqual(agent.decide(), "HEAT_ON")

        agent.perceive({"observation": 24})
        self.assertEqual(agent.decide(), "COOL_ON")

        agent.perceive({"observation": 22})
        self.assertEqual(agent.decide(), "IDLE")

    def test_llm_config_defaults_are_available(self) -> None:
        config = LLMConfig(model="demo", api_key="secret")

        self.assertEqual(config.model, "demo")
        self.assertEqual(config.api_key, "secret")
        self.assertEqual(config.max_tokens, 1000)
        self.assertEqual(config.temperature, 1.0)
