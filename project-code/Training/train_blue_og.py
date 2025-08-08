from stable_baselines3 import PPO
from CybORG import CybORG
from DualRedWrapper import DualRedWrapper
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
import inspect
import os

CONFIG = {
    "n_timesteps": 4_000_000,
    "use_green": True,
    "random_strategy": True,
    "logging_path": os.path.join('logs'),
    "model_save_filename": "trained_defender_model",
    "max_ep_timesteps": 100,
    "best_model_folder": "saved_agents",
    "log_interval": 10, 
    "eval_freq": 50_000,
    "scenario_file": 'Scenario2.yaml',
    "n_envs" : 1,
    "seed": 101
}
PPO_HPARAMS = {
    'policy_type': 'MlpPolicy',
    'batch_size': 30,
    'clip_range': 0.24871811066059937, 
    'ent_coef': 0.0024817668503458617, 
    'gae_lambda': 0.9558492466352743, 
    'gamma': 0.9617027667012086, 
    'learning_rate': 0.00023209024806257562, 
    'n_epochs': 6, 
    'n_steps': 9000,
    'vf_coef': 0.5
}

def make_vec_env(rank: int, seed: int = 0):
    """
    Utility function for creating a custom environment for multiprocessed training.

    :param rank: index of the subprocess
    :param seed: the initial seed for RNG
    """
    def _init():
        env = DualRedWrapper(
            config_path=CONFIG["scenario_file"], 
            use_green=CONFIG["use_green"], 
            random_strategy=CONFIG["random_strategy"], 
            max_ep_timesteps=CONFIG["max_ep_timesteps"]
            )
        env.set_seed(seed + rank)
        return env
    set_random_seed(seed)
    return _init

if __name__ == "__main__":
   
    # Initialise environment
    path = str(inspect.getfile(CybORG))
    cyborg_path = path[:-10] + '/Shared/Scenarios/Scenario2.yaml'
    if CONFIG["n_envs"] > 1:
        env = DummyVecEnv([make_vec_env(i, CONFIG['seed']) for i in range(CONFIG['n_envs'])])
    else:
        env = DualRedWrapper(config_path=CONFIG["scenario_file"], use_green=CONFIG["use_green"], random_strategy=CONFIG["random_strategy"], max_ep_timesteps=CONFIG["max_ep_timesteps"])
    eval_env = DualRedWrapper(config_path=CONFIG["scenario_file"], use_green=CONFIG["use_green"], random_strategy=CONFIG["random_strategy"], max_ep_timesteps=CONFIG["max_ep_timesteps"])

    eval_callback = EvalCallback(eval_env, best_model_save_path=CONFIG["best_model_folder"],
                                 log_path=CONFIG["logging_path"], eval_freq=CONFIG["eval_freq"], 
                                 deterministic=True, render=False)

    model = PPO(PPO_HPARAMS["policy_type"], env, learning_rate=PPO_HPARAMS["learning_rate"], n_steps=PPO_HPARAMS["n_steps"],
            batch_size=PPO_HPARAMS["batch_size"], gamma=PPO_HPARAMS["gamma"], ent_coef=PPO_HPARAMS["ent_coef"],
            clip_range=PPO_HPARAMS["clip_range"], gae_lambda=PPO_HPARAMS["gae_lambda"], n_epochs=PPO_HPARAMS["n_epochs"],
            vf_coef=PPO_HPARAMS["vf_coef"], verbose=1, tensorboard_log=CONFIG["logging_path"])
    
    # Train model
    print(f'Training blue agent for {CONFIG["n_timesteps"]} timesteps with reduced defender action space scenario')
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