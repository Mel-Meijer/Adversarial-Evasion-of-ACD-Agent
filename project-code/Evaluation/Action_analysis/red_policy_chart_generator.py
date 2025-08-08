import json
import matplotlib.pyplot as plt
import pandas as pd
from math import pi
import numpy as np

ADV_FILE = "actions_adv"
MEANDER_FILE = "actions_meander"
B_LINE_FILE = "actions_b_line"
PLOT_FILE = "policy_radar_plot.png"

def count_actions(actions: list, action_file: str): 
    action_counts = {action : 0 for action in actions}

    with open(action_file, "r") as f:
        action_lists = json.load(f)
    
    for list in action_lists:
        for action in list:
            if "DiscoverRemoteSystems" in action:
                action_counts["DiscoverRemoteSystems"] += 1
            elif "DiscoverNetworkServices" in action:
                action_counts["DiscoverNetworkServices"] += 1
            elif "ExploitRemoteService" in action:
                action_counts["ExploitRemoteService"] += 1
            elif "PrivilegeEscalate" in action:
                action_counts["PrivilegeEscalate"] += 1
            elif "Impact" in action:
                action_counts["Impact"] += 1
            else:
                action_counts["InvalidAction"] += 1

    action_counts_list = [
        action_counts["DiscoverNetworkServices"],
        action_counts["DiscoverRemoteSystems"],
        action_counts["InvalidAction"],
        action_counts["Impact"],
        action_counts["PrivilegeEscalate"],
        action_counts["ExploitRemoteService"]
    ]

    return action_counts_list

if __name__ == "__main__":
    agents = ['a) Meander Red Agent', 'b) B-Line Red Agent', 'c) Adversarial Red Agent']
    actions = ["DiscoverNetworkServices", "DiscoverRemoteSystems", "InvalidAction", "Impact", "PrivilegeEscalate", "ExploitRemoteService"]
    action_names = ["Scan", "Discover", "Invalid", "Impact", "Escalate", "Exploit"]

    meander_counts = count_actions(actions=actions, action_file=MEANDER_FILE)
    b_line_counts = count_actions(actions=actions, action_file=B_LINE_FILE)
    adv_counts = count_actions(actions=actions, action_file=ADV_FILE)

    data = [meander_counts, b_line_counts, adv_counts]
    data_percentages = []
    for list in data:
        total = sum(list)
        percentages = [(value / total) * 100 for value in list]
        data_percentages.append(percentages)

    num_actions = len(actions)
    colors = ['r', 'r', 'r']

    # Compute angle for each axis
    angles = [n / float(num_actions) * 2 * pi for n in range(num_actions)]
    angles += angles[:1]  # Complete the loop

    # Create radar chart
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        values = data_percentages[i] + data_percentages[i][:1]  # Ensure the loop is closed
        ax.plot(angles, values, color=colors[i], linewidth=2, linestyle='solid')
        ax.fill(angles, values, color=colors[i], alpha=0.4)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(action_names)
        ax.set_title(agents[i], size=15, color=colors[i], y=1.1)

        yticks = np.linspace(0, 60, 5)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{int(y)}%" for y in yticks], color='grey', size=10)
        ax.yaxis.set_tick_params(labelsize=10)

    plt.suptitle("Radar Charts for Different Red Agent Policies \n(% Actions over 1000 Episodes)", size=20)
    plt.tight_layout(pad=3.0)
    plt.savefig(PLOT_FILE, format='png', dpi=300)
    plt.close()
