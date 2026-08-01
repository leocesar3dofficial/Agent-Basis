from pprint import pprint

from agent_basis import Environment, ThermostatAgent


def main() -> None:
    agent = ThermostatAgent(target_temp=22)
    env = Environment([18, 20, 22, 24, 21])
    agent.run(env)
    pprint(agent.history)


if __name__ == "__main__":
    main()
