from stable_baselines3 import PPO
from CybORG import CybORG
from CybORG.Agents import BlueMonitorAgent, GreenAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from stable_baselines3.common.callbacks import EvalCallback
import os
import torch.nn as nn
from typing import Callable

def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    :param initial_value: Initial learning rate.
    :return: schedule that computes
      current learning rate depending on remaining progress
    """
    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0.

        :param progress_remaining:
        :return: current learning rate
        """
        return progress_remaining * initial_value

    return func

CONFIG = {
    "n_timesteps": 600_000, 
    "use_green": True, 
    "logging_path": os.path.join('logs'),
    "model_save_filename": "base_attack_model",
    "best_model_folder": "saved_agents",
    "wandb_project_name": "Adversarial Initial Monitor Training",
    "max_ep_timesteps": 100,  
    "scenario_file": "Scenario2.yaml",
    "log_interval": 5,
    "eval_freq": 10_000
}

# Initialise environment
agents = {'Blue':BlueMonitorAgent, 'Green':GreenAgent} if CONFIG['use_green'] else {'Blue':BlueMonitorAgent}
cyborg = CybORG(CONFIG['scenario_file'], 'sim', agents=agents)
ENV = ChallengeWrapper(env=cyborg, agent_name='Red', max_steps=CONFIG["max_ep_timesteps"])
eval_cyborg = CybORG(CONFIG['scenario_file'], 'sim', agents=agents)
eval_env = ChallengeWrapper(env=eval_cyborg, agent_name='Red', max_steps=CONFIG["max_ep_timesteps"])

RED_TUNED_HPARAMS = {
    "policy": "MlpPolicy",
    "env": ENV,
    "batch_size": 512,
    "n_steps": 2048,
    "gamma": 0.9,
    "learning_rate": 0.0015141428120948393,
    "learning_rate": linear_schedule(0.0015141428120948393),
    "ent_coef": 0.0037101435732537187,
    "clip_range": 0.1,
    "n_epochs": 20,
    "gae_lambda": 1.0,
    "max_grad_norm": 0.7,
    "vf_coef": 0.2366557091693869,
    "policy_kwargs": dict(
        net_arch = dict(pi=[256, 256], vf=[256, 256]),
        activation_fn = nn.Tanh,
        ortho_init = True)
}

if __name__ == "__main__":
    eval_callback = EvalCallback(eval_env, best_model_save_path=CONFIG["best_model_folder"],
                                 log_path=CONFIG["logging_path"], eval_freq=CONFIG["eval_freq"], 
                                 deterministic=True, render=False)

    model = PPO(**RED_TUNED_HPARAMS, verbose=1, tensorboard_log=CONFIG["logging_path"])
    
    # Train model
    print(f'Training for {CONFIG["n_timesteps"]} timesteps with scenario {CONFIG["scenario_file"]}')

    model.learn( 
        total_timesteps=CONFIG["n_timesteps"],
        progress_bar=True,
        callback=eval_callback,
        log_interval=CONFIG["log_interval"],
        reset_num_timesteps=True
    )

    # Save model
    print(f'Training completed, saving model to {CONFIG["model_save_filename"]}')
    model_path = os.path.join('saved_agents', CONFIG["model_save_filename"])
    model.save(os.path.join(model_path))