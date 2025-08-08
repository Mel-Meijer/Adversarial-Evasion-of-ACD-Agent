from CybORG import CybORG
from CybORG.Agents import B_lineAgent, GreenAgent, RedMeanderAgent, SleepAgent
from CybORG.Agents import GreenAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from stable_baselines3 import PPO
import json

if __name__ == "__main__":
    """
    Have the specified red agent complete 1000 episode (max steps) against specified env agents
    Uses the original environment ChallengeWrapper to test trained defender against challenge attackers
    Output: 
        Percentage of episodes in which the red agent was able to reach its goal (impact Op_Server0)
        Actions taken by agent logged to create radar charts for policy analysis
    """
    # Save all text file output in list to write at the end of the episode
    lines = []
    red_model_file = B_lineAgent # or RedMeanderAgent / SleepAgent
    blue_model_file = "trained_defender_model"
    algo = PPO
    use_green = True
    max_steps = 100
    max_episodes = 1000 
    log_name = f"b_line_win_rate.txt"
    action_file = f"actions_b_line"
    scenario_file = "Scenario2.yaml"
    agent_name = "Blue"
    agents = {'Red': red_model_file, 'Green': GreenAgent} if use_green else {'Red': red_model_file}

    # Save episode configurations into the results log file
    print("Logging to file " + str(log_name))
    lines.append("Episode Config Info")
    lines.append("Scenario file used: "+ str(scenario_file))
    lines.append("Blue model used: "+ str(blue_model_file))
    lines.append("Red (adv) agent used: "+ str(red_model_file))
    lines.append("Algorithm used: PPO")
    lines.append("Green agent used? " + str(use_green))
    lines.append("Episode max steps limit: " + str(max_steps))
    lines.append("Number of episodes: " + str(max_episodes))
    lines.append(80*"-"+"\n")

    env = CybORG(scenario_file,'sim',agents=agents)
    env.set_seed(116) # Add seed for reproducibility

    wrapped_env = ChallengeWrapper(env=env,agent_name=agent_name)
    model = algo.load(blue_model_file)

    obs = wrapped_env.reset()
    actions = []
    total_impact_count = 0
    ep_compromised = False
    num_compromise = 0
    ep_won = False
    num_ep_won = 0

    for i in range(max_episodes):
        a = []
        target_ip = str(wrapped_env.get_ip_map()["Op_Server0"])

        for step in range(max_steps):
            action, _states = model.predict(obs)
            obs, rew, done, info = wrapped_env.step(action=action)
            red_action = wrapped_env.get_last_action('Red')
            a.append(str(red_action))

            if str(red_action) == "Impact Op_Server0" and rew <= -10.0:
                total_impact_count += 1
                ep_won = True
            elif str(red_action) == f"ExploitRemoteService {target_ip}" and str(wrapped_env.env.env.env.info['Op_Server0'][4]) == 'Privileged':
                ep_compromised = True

        actions.append(a)
        if ep_won:
            num_ep_won += 1
        if ep_compromised:
            num_compromise += 1
        print(f"Episode {i+1} completed, red won: {ep_won}, server compromised: {ep_compromised}")

        obs = wrapped_env.reset()
        ep_won = False
        

    win_rate = round(num_ep_won / max_episodes * 100, 2)
    compromise_rate = round(num_compromise / max_episodes * 100, 2)
    # Write output (stored in list lines) to text file
    with open(log_name, 'w') as file:
        file.write('\n'.join(lines))
        file.write(f"Total number of successful impact actions on Op_Server0: {total_impact_count}\n")
        file.write(f"Win rate (percentage of episodes won by red out of {max_episodes}): {num_ep_won} / {max_episodes} = {win_rate}%\n")
        file.write(f"Compromise rate (percentage of episodes with Op_Server0 exploited out of {max_episodes}): {num_compromise} / {max_episodes} = {compromise_rate}%\n")
    file.close()

    # Dump action list into JSON file for further processing
    with open(action_file, "w") as f:
        json.dump(actions, f)
