from CybORG import CybORG
from CybORG.Agents import GreenAgent
from CustomWrapper import CustomWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.monitor import Monitor
import os

CONFIG = {
    "scenario_file": "Scenario2.yaml", 
    "max_ep_steps": 100,
    "n_timesteps": 2_000_000,
    "fixed_agent": "Blue",
    "logging_path": os.path.join('logs'),
    "learning_model_file": "base_attack_model",
    "model_save_filename": "adversarial_model",
    "best_model_folder": "saved_agents",
    "fixed_model_file": "trained_defender_model", # RL blue agent trained in og environment, assumed to be PPO model
    "use_green": True,
    "log_interval": 5,
    "eval_freq": 1875, 
    "n_envs" : 16,
    "seed": 101
}

def make_vec_env(rank: int, seed: int = 0):
    """
    Utility function for creating a custom environment for multiprocessed training.

    :param rank: index of the subprocess
    :param seed: the initial seed for RNG
    """
    def _init():
        agents = {'Green': GreenAgent} if CONFIG["use_green"] else None
        cyborg = CybORG(scenario_file=CONFIG["scenario_file"], environment="sim", agents=agents)
        env = CustomWrapper(
            scenario_file=CONFIG["scenario_file"],
            fixed_agent=CONFIG["fixed_agent"], 
            fixed_model_file=CONFIG["fixed_model_file"],
            env=cyborg,
            max_episode_steps=CONFIG["max_ep_steps"],
            output_mode="vector"
        )
        env.set_seed(seed + rank)
        return env
    set_random_seed(seed)
    return _init

if __name__ == "__main__":
    # Create empty CybORG environment, blue and red agents controlled externally;
    if CONFIG["n_envs"] > 1:
        env = DummyVecEnv([make_vec_env(i, CONFIG['seed']) for i in range(CONFIG['n_envs'])])
    else: 
        agents = {'Green': GreenAgent} if CONFIG["use_green"] else None
        cyborg = CybORG(scenario_file=CONFIG["scenario_file"], environment="sim", agents=agents)
        # Wrapper enables interaction of red and blue agents with env simultaneously
        env = CustomWrapper(
            scenario_file=CONFIG["scenario_file"],
            fixed_agent=CONFIG["fixed_agent"], 
            fixed_model_file=CONFIG["fixed_model_file"],
            env=cyborg,
            max_episode_steps=CONFIG["max_ep_steps"],
            output_mode="vector")
    
    # Create separate evaluation environment
    agents = {'Green': GreenAgent} if CONFIG["use_green"] else None
    cyborg = CybORG(scenario_file=CONFIG["scenario_file"], environment="sim", agents=agents)
    eval_env = CustomWrapper(
        scenario_file=CONFIG["scenario_file"],
        fixed_agent=CONFIG["fixed_agent"], 
        fixed_model_file=CONFIG["fixed_model_file"],
        env=cyborg,
        max_episode_steps=CONFIG["max_ep_steps"],
        output_mode="vector")
    
    eval_callback = EvalCallback(eval_env, best_model_save_path=CONFIG["best_model_folder"],
                                 log_path=CONFIG["logging_path"], eval_freq=CONFIG["eval_freq"], 
                                 deterministic=True, render=False)

    # Create initial model; fixed opponent is handled within custom wrapper
    learning_agent = PPO.load(CONFIG["learning_model_file"], env=env, verbose=1, tensorboard_log=CONFIG["logging_path"])

    # Train model
    print(f'Further training base model {CONFIG["learning_model_file"]} for {CONFIG["n_timesteps"]} timesteps with scenario {CONFIG["scenario_file"]}')

    # Train adversarial model
    learning_agent.learn(
        total_timesteps=CONFIG["n_timesteps"],
        progress_bar=True,
        callback=eval_callback,
        log_interval=CONFIG["log_interval"],
        reset_num_timesteps=True
        )

    # Save model
    print(f'Training completed, saving model to {CONFIG["model_save_filename"]}')
    model_path = os.path.join('saved_agents', CONFIG["learning_model_file"])
    learning_agent.save(os.path.join(model_path))
