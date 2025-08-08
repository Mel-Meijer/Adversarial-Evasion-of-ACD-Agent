from CybORG import CybORG
from CybORG.Agents.Wrappers.TrueTableWrapper import true_obs_to_table
from CybORG.Agents import GreenAgent
from stable_baselines3 import PPO
from CustomWrapper import CustomWrapper

if __name__ == "__main__":
    """
    Have the specified blue agent complete one episode (max steps) against specified env agents
    Output: text file with truth tables, agent actions and rewards after each step
    """
    # Save all text file output in list to write at the end of the episode
    lines = []
    adv_model_file = "adversarial_model" 
    blue_model_file = "trained_defender_model" 
    algo = PPO
    use_green = True
    max_steps = 100
    log_name = "adv_sample_ep.txt" 
    scenario_file = "Scenario2.yaml"

    # Save episode configurations into the results log file
    print("Logging to file " + str(log_name))
    lines.append("Episode Config Info")
    lines.append("Scenario file used: "+ str(scenario_file))
    lines.append("Blue model used: "+ str(blue_model_file))
    lines.append("Red adv agent used: "+ str(adv_model_file))
    lines.append("Algorithm used: PPO")
    lines.append("Green agent used? " + str(use_green))
    lines.append("Episode max steps limit: " + str(max_steps))
    lines.append("Scenario file used: " + str(scenario_file))
    lines.append(80*"-"+"\n")

    # Create environment
    agents = {'Green': GreenAgent} if use_green else None

    env = CybORG(scenario_file,'sim',agents=agents)
    env.set_seed(116) # Add seed for reproducibility

    wrapped_env = CustomWrapper(
            scenario_file=scenario_file,
            fixed_agent='blue',
            fixed_model_file=blue_model_file,
            env=env,
            max_episode_steps=max_steps,
            output_mode="vector")
    model = algo.load(adv_model_file)

    obs = wrapped_env.reset()
    total_rew = 0

    for step in range(max_steps):
        action, _states = model.predict(obs)
        obs, rew, done, info = wrapped_env.step(action=action)
        total_rew += rew
        # Save step info
        lines.append("Step number: " + str(step+1))

        blue_action = wrapped_env.get_last_action('Blue')
        lines.append('Blue action: '+ str(blue_action))

        green_action = wrapped_env.get_last_action('Green')
        lines.append('Green action: '+ str(green_action))

        red_action = wrapped_env.get_last_action('Red')
        if str(red_action) == 'InvalidAction':
            lines.append(f'Red action: {str(red_action)}, attempted {wrapped_env.possible_actions[action]}')
        else:
            lines.append('Red action: '+ str(red_action))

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
