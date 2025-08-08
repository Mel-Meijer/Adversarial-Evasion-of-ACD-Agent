# Research Abstract
Autonomous cyber defence trains intelligent blue agents that can protect systems independently, without human oversight. Recent research in this field often uses deep reinforcement learning to train and evaluate blue agents against simulated cyber attacks. However, most training relies on static, hardcoded red agents, which may fail to reflect real-world adversarial strategies. Moreover, deep reinforcement learning policies are potentially vulnerable to adversarial perturbations, raising the following question: can attackers exploit these vulnerabilities by choosing actions that cause the blue agent to make mistakes, allowing the attacker to evade detection? In this work, we use the CybORG environment to show that a carefully designed adversarial policy can substantially degrade the performance of a blue agent trained on hardcoded red agents. Our results indicate that, while the blue agent successfully contains the original red agents, its ability to protect a target operational server drops by over 40\% when pitted against the adversarial agent. These findings confirm the effectiveness of adversarial policies against blue agents, and highlight the need for robust training methodologies to ensure the robustness of autonomous cyber defence solutions.

# Code Reference
The code produced for the purpose of this project makes use of the source code from the Cyber Autonomy Gym for Experimentation (CAGE) Challenge 2, as cited by the below reference:
```
@article{kiely2023autonomous,
  title={On Autonomous Agents in a Cyber Defence Environment},
  author={Kiely, Mitchell and Bowman, David and Standen, Maxwell and Moir, Christopher},
  journal={arXiv preprint arXiv:2309.07388},
  year={2023}
} 
```

# Setup and Installation of original CAGE CybORG environment and project requirements

## Clone and install the CAGE Challenge 2 repository
```git clone https://github.com/cage-challenge/cage-challenge-2```

## From the cage-challenge-2/CybORG directory
```pip install -e .```

## Install this project's requirements
```pip install -r requirements.txt```

# What is included in this project repository?

```New_Env_Wrappers/:``` Directoy for environment wrappers used for this project, in addition to those provided by the original CybORG environment. 

```Training:``` Directory for training programmes for each agent developed for this project, as well as the hyperparameter tuning programme for the RL-based red agent. 

```Evaluation:``` Directory for evaluation and analysis files including the evaluation programmes for the static challenge attackers as well as the adversarial attacker, evaluation results files for each agent and the policy analysis files.  

```Visualisation:``` Directory for visualisation files including network diagram, program to run example episodes, example episode results files, the log_to_gif pyton program to convert such an episode log file into a GIF animation of the network state and saved final GIFs. 