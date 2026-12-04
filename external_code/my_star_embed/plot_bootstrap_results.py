import pandas as pd
import glob
import os
import matplotlib.pyplot as plt

# Data configuration from your environment
path_list = [
    {"path":"<LOCAL_TIMESERIES_ROOT>/hand_crafted_feature/handcrafted_out/b_linear","model_name":"Hand-crafted"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-2/b_linear","model_name":"Chronos-2"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-bolt/b_linear","model_name":"Chronos-Bolt-tiny"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/astromer-2/b_linear","model_name":"Astromer-2"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/falco/starembed_embeddings_falco/b_linear","model_name":"FALCO"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa_clip/emb/b_linear","model_name":"Our model"},
    # {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_clip/emb/b_linear","model_name":"CLIP only"},
    # {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa/emb/b_linear","model_name":"LeJEPA only"},
    # {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_lejepa_clip/emb/b_linear","model_name":"Numeric only"},
    # {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_lejepa_clip/emb/b_linear","model_name":"Raw only"},
]

shots = [1, 5, 20, 100]

# Define which metrics to pull from which rows/columns
# Format: { Plot_Title: (CSV_Row_Label, Mean_Column, Std_Column) }
metrics_map = {
    'Accuracy': ('accuracy', 'f1-score_mean', 'f1-score_std'),
    'Recall': ('macro avg', 'recall_mean', 'recall_std'),
    'Precision': ('macro avg', 'precision_mean', 'precision_std'),
    'F1-Score': ('macro avg', 'f1-score_mean', 'f1-score_std')
}

# Initialize the figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
axes = axes.flatten()
titles = list(metrics_map.keys())

# Iterate through each model
for model in path_list:
    model_results = {title: {'means': [], 'stds': []} for title in titles}
    valid_shots = []

    for n in shots:
        file_pattern = os.path.join(model["path"], f'**/n{n}/*.csv')
        files = glob.glob(file_pattern, recursive=True)
        
        if files:
            df = pd.read_csv(files[0])
            valid_shots.append(n)
            
            for title, (row_label, m_col, s_col) in metrics_map.items():
                row = df[df.iloc[:, 0] == row_label]
                # Scale to percentage
                model_results[title]['means'].append(row[m_col].values[0] * 100)
                model_results[title]['stds'].append(row[s_col].values[0] * 100)

    # Plot this model's data on all 4 subplots
    for i, title in enumerate(titles):
        axes[i].errorbar(
            valid_shots, 
            model_results[title]['means'], 
            yerr=model_results[title]['stds'], 
            label=model["model_name"],
            fmt='-o', 
            capsize=4, 
            markersize=5,
            linewidth=1.5,
            alpha=0.8
        )

# Final formatting for the subplots
for i, ax in enumerate(axes):
    ax.set_title(titles[i], fontweight='bold')
    ax.set_ylabel('Score [%]')
    ax.set_xlabel('Samples per Class [n]')
    ax.set_xticks(shots)
    ax.set_xscale('log') # Optional: log scale often looks better for 1, 5, 20, 100
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, linestyle='--', alpha=0.6)

# Create a single legend for the entire figure
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.05))

plt.tight_layout()
plt.subplots_adjust(bottom=0.1) # Make room for the legend
plt.savefig("logistic_bootstrap.pdf", bbox_inches='tight')