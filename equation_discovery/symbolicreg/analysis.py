import os
import json
import matplotlib
from matplotlib import pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict
import scienceplots

plt.style.use('science')

carbon = {
  "black": { "100": "#000000" },
  "white": { "0": "#ffffff" },
  "blue": { "10": "#edf5ff", "20": "#d0e2ff", "30": "#a6c8ff", "40": "#78a9ff", "50": "#4589ff", "60": "#0f62fe", "70": "#0043ce", "80": "#002d9c", "90": "#001d6c", "100": "#001141" },
  "coolGray": { "10": "#f2f4f8", "20": "#dde1e6", "30": "#c1c7cd", "40": "#a2a9b0", "50": "#878d96", "60": "#697077", "70": "#4d5358", "80": "#343a3f", "90": "#21272a", "100": "#121619" },
  "cyan": { "10": "#e5f6ff", "20": "#bae6ff", "30": "#82cfff", "40": "#33b1ff", "50": "#1192e8", "60": "#0072c3", "70": "#00539a", "80": "#003a6d", "90": "#012749", "100": "#061727" },
  "gray": { "10": "#f4f4f4", "20": "#e0e0e0", "30": "#c6c6c6", "40": "#a8a8a8", "50": "#8d8d8d", "60": "#6f6f6f", "70": "#525252", "80": "#393939", "90": "#262626", "100": "#161616" },
  "green": { "10": "#defbe6", "20": "#a7f0ba", "30": "#6fdc8c", "40": "#42be65", "50": "#24a148", "60": "#198038", "70": "#0e6027", "80": "#044317", "90": "#022d0d", "100": "#071908" },
  "magenta": { "10": "#fff0f7", "20": "#ffd6e8", "30": "#ffafd2", "40": "#ff7eb6", "50": "#ee5396", "60": "#d02670", "70": "#9f1853", "80": "#740937", "90": "#510224", "100": "#2a0a18" },
  "orange": { "10": "#fff2e8", "20": "#ffd9be", "30": "#ffb784", "40": "#ff832b", "50": "#eb6200", "60": "#ba4e00", "70": "#8a3800", "80": "#5e2900", "90": "#3e1a00", "100": "#231000" },
  "purple": { "10": "#f6f2ff", "20": "#e8daff", "30": "#d4bbff", "40": "#be95ff", "50": "#a56eff", "60": "#8a3ffc", "70": "#6929c4", "80": "#491d8b", "90": "#31135e", "100": "#1c0f30" },
  "red": { "10": "#fff1f1", "20": "#ffd7d9", "30": "#ffb3b8", "40": "#ff8389", "50": "#fa4d56", "60": "#da1e28", "70": "#a2191f", "80": "#750e13", "90": "#520408", "100": "#2d0709" },
  "teal": { "10": "#d9fbfb", "20": "#9ef0f0", "30": "#3ddbd9", "40": "#08bdba", "50": "#009d9a", "60": "#007d79", "70": "#005d5d", "80": "#004144", "90": "#022b30", "100": "#081a1c" },
  "warmGray": { "10": "#f7f3f2", "20": "#e5e0df", "30": "#cac5c4", "40": "#ada8a8", "50": "#8f8b8b", "60": "#726e6e", "70": "#565151", "80": "#3c3838", "90": "#272525", "100": "#171414" },
  "yellow": { "10": "#fcf4d6", "20": "#fddc69", "30": "#f1c21b", "40": "#d2a106", "50": "#b28600", "60": "#8e6a00", "70": "#684e00", "80": "#483700", "90": "#302400", "100": "#1c1500" },
  "rose": { "10": "#fcf2ed", "20": "#f9d9d1", "30": "#f0b8a7", "40": "#e99179", "50": "#d37258", "60": "#ab5638", "70": "#853c27", "80": "#622517", "90": "#46170c", "100": "#2a0d09" },
  "almond": { "10": "#f8f3ea", "20": "#efdcc8", "30": "#e1bd9f", "40": "#d1a080", "50": "#b88361", "60": "#97633f", "70": "#76472b", "80": "#55301e", "90": "#3a1e12", "100": "#27120a" }
}

matplotlib.style.use({
    'axes.edgecolor': carbon['gray']['90'],
    'xtick.color': carbon['gray']['90'],
    'ytick.color': carbon['gray']['90'],
    'axes.labelcolor': carbon['gray']['90'],
    'axes.titlecolor': carbon['gray']['90'],
})

matplotlib.rcParams['text.usetex'] = False

model_label_colors = {
    "EvoDiverse": carbon["orange"],
    "Ensemble": carbon["teal"],
    "Tempering": carbon["purple"],
}

model_label_pretty = {
    "EvoDiverse": "EvoDiverse",
    "Ensemble": "Ensemble\n(LLM-SR)",
    "Tempering": "Tempering",
    "claude-sonnet-4.5": "claude-sonnet-4.5",
    "deepseek-R1": "deepseek-R1",
    "gpt-5": "gpt-5",
    "gpt-5-chat": "gpt-5-chat"
}

desired_order = ["Tempering", "Ensemble", "EvoDiverse"]
default_cmap = plt.cm.tab10

colors = [carbon["teal"],carbon["orange"],carbon["purple"],]


def get_curve_color(label, idx):
    if label in model_label_colors:
        return model_label_colors[label]
    return default_cmap(idx)

# Load from the JSONL file
path = "logs/BioPopGrowth/multi_method_analysis/Bio/DeepSeek-V3.2/score_curves"
points_jsonl_path = os.path.join(path, "median_NMSE_evolution_deepseek_phys.jsonl")

# Dict of {label: (list of iteration, list of nmse)}
plot_points = defaultdict(lambda: ([], []))

with open(points_jsonl_path, "r") as f:
    for line in f:
        point = json.loads(line)
        label = point["label"]
        plot_points[label][0].append(point["iteration"])
        plot_points[label][1].append(point["nmse"])

# Order the models for legend/etc
sorted_labels = [k for k in desired_order if k in plot_points] + [k for k in plot_points.keys() if k not in desired_order]

fig, ax = plt.subplots(figsize=(4,3))
legend_handles = []

for idx, label in enumerate(sorted_labels):
    x = np.array(plot_points[label][0])
    y = np.array(plot_points[label][1])
    color = get_curve_color(label, idx)
    pretty_label = model_label_pretty.get(label, label)

    # Filter out nonpositive and nan y
    mask = np.isfinite(y) & (y > 0)
    x_filtered = x[mask]
    y_filtered = y[mask]

    # Use dot marker for points (match attached)
    plt.scatter(
        x_filtered, y_filtered, color=colors[idx]["40"], marker='o', label=None,
        alpha=0.65, s=25, edgecolor='none', zorder=2
    )
    # For legend: add invisible scatter with square for this model
    square_handle = plt.Line2D(
        [], [], marker='s', color='none', label=pretty_label,
        markerfacecolor=color["30"], markeredgecolor='none', markersize=8
    )
    legend_handles.append(square_handle)

# plt.xscale("log")
plt.yscale("log")
plt.xlabel("Iteration", fontsize=13)
plt.ylabel("Normalized MSE", fontsize=13)
# plt.xticks([1, 5, 10, 50, 100, 500, 1000], ["1", "5", "10", "50", "100", "500", "1000"], fontsize=11)
# plt.xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"], fontsize=11)
plt.xticks([1, 500, 1000], ["1", "500", "1000"], fontsize=11)
plt.yticks(fontsize=11)
plt.grid(axis='both', color=carbon["gray"]["30"], lw=0.8, zorder=0)
plt.grid(which='minor', axis='both', color=carbon["gray"]["20"], lw=0.22, linestyle=':', alpha=0.6, zorder=0)
plt.legend(
    handles=legend_handles,
    title="DeepSeek-v3.2", fontsize=10, title_fontsize=10, frameon=False, handletextpad=0.7, borderaxespad=0.7,
    loc='upper right'
)

plt.tight_layout()
plt.savefig(path + "median_NMSE_curve_deepseek_phys.pdf", dpi=300)