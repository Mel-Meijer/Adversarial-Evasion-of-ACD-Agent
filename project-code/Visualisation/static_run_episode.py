from CybORG import CybORG
from CybORG.Agents import B_lineAgent, GreenAgent, RedMeanderAgent, BlueMonitorAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from CybORG.Agents.Wrappers.TrueTableWrapper import true_obs_to_table
from stable_baselines3 import PPO
import inspect

if __name__ == "__main__":
    """
    Have the specified blue agent complete one episode (max steps) against specified env agents
    Output: text file with truth tables, agent actions and rewards after each step
    """
    # Save all text file output in list to write at the end of the episode
    lines = []
    model_file = "trained_defender_model"
    algo = PPO
    blue_agent = BlueMonitorAgent
    red_agent = B_lineAgent # or RedMeanderAgent
    use_green = True
    max_steps = 100
    log_name = "og_sample_episode.txt"
    scenario_file = "Scenario2.yaml"
    agent_name = "Blue"
    agents = {'Red': red_agent, 'Green': GreenAgent} if use_green else {'Red': red_agent}

    # Save episode configurations into the results log file
    print("Logging to file " + str(log_name))
    lines.append("Episode Config Info")
    lines.append("Blue model used: "+ str(model_file))
    lines.append("Red agent used: "+ str(red_agent))
    lines.append("Algorithm used: PPO")
    lines.append("Green agent used? " + str(use_green))
    lines.append("Episode max steps limit: " + str(max_steps))
    lines.append("Scenario file used: " + str(scenario_file))
    lines.append(80*"-"+"\n")

    # Create environment
    # Get path to a .yaml scenario file which defines the network layout and agent action spaces
    path = str(inspect.getfile(CybORG))
    path = path[:-10] + '/Shared/Scenarios/Scenario2.yaml'    

    env = CybORG(scenario_file,'sim',agents=agents)
    env.set_seed(116) # Add seed for reproducibility

    # Load agent if user has specified a model file through argparse
    if model_file is not None and algo is not None:
        wrapped_env = ChallengeWrapper(env=env,agent_name=agent_name)
        model = algo.load(model_file)

        obs = wrapped_env.reset()
        total_rew = 0

        for step in range(max_steps):
            action, _states = model.predict(obs)
            obs, rew, done, info = wrapped_env.step(action)
            total_rew += rew
            # Save step info
            lines.append("Step number: " + str(step+1))

            blue_action = wrapped_env.get_last_action('Blue')
            lines.append('Blue action: '+ str(blue_action))

            green_action = wrapped_env.get_last_action('Green')
            lines.append('Green action: '+ str(green_action))

            red_action = wrapped_env.get_last_action('Red')
            if str(red_action) == 'InvalidAction':
                lines.append(f'Red action: {str(red_action)}, attempted {wrapped_env.env.env.possible_actions[action]}')
            else:
                lines.append(f'Red action: {str(red_action)}')

            lines.append('Step reward: '+ str(rew))
            lines.append('Total reward: '+ str(total_rew))

            true_state = env.get_agent_state('True')
            true_table = true_obs_to_table(true_state,env)
            lines.append(str(true_table))
            lines.append("End of step " + str(step+1))
            lines.append("")

    # Write output (stored in list lines) to text file
    with open(log_name, 'w') as file:
        file.write('\n'.join(lines))
    file.close()
