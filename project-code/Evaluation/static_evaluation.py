from CybORG import CybORG
from CybORG.Agents import B_lineAgent, GreenAgent, RedMeanderAgent, SleepAgent
from CybORG.Agents import GreenAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from stable_baselines3 import PPO
import json
from statistics import mean, stdev

if __name__ == "__main__":
    """
    Have the specified red agent complete 1000 episode (max steps) against specified env agents
    Uses the original environment ChallengeWrapper to assess trained defender against challenge attackers
    Output: 
        Total and mean reward obtained by blue agent across the 1000 sample episodes
    """
    # Save all text file output in list to write at the end of the episode
    lines = []
    red_model_file = B_lineAgent # or RedMeanderAgent / SleepAgent
    blue_model_file = "trained_defender_model"
    algo = PPO
    use_green = True
    max_steps = 100
    max_episodes = 1000
    log_name = f"b_line_reward_eval.txt"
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
    lines.append("Scenario file used (og blue reward function): " + str(scenario_file))
    lines.append(80*"-"+"\n")

    env = CybORG(scenario_file,'sim',agents=agents)
    env.set_seed(116) # Add seed for reproducibility

    wrapped_env = ChallengeWrapper(env=env,agent_name=agent_name)
    model = algo.load(blue_model_file)

    obs = wrapped_env.reset()
    ep_rewards = []

    for i in range(max_episodes):
        r = []

        for step in range(max_steps):
            action, _states = model.predict(obs)
            obs, rew, done, info = wrapped_env.step(action=action)
            
            rewards = wrapped_env.get_rewards()
            blue_reward = rewards['Blue']
            r.append(blue_reward)

        print(f"Episode {i+1} completed, total blue reward: {sum(r)}")
        ep_rewards.append(sum(r))
        obs = wrapped_env.reset()

        
    total_rew = sum(ep_rewards)
    mean_rew = mean(ep_rewards)
    std_rew = stdev(ep_rewards)

    # Write output (stored in list lines) to text file
    with open(log_name, 'w') as file:
        file.write('\n'.join(lines))
        file.write(f"Total reward obtained by blue agent over {max_episodes} episodes: {total_rew}\n")
        file.write(f"Mean reward obtained by blue agent over {max_episodes} episodes: {mean_rew}, standard deviation: {std_rew}\n")
    file.close()
