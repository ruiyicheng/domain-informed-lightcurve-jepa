# import pandas as pd
# import glob
# path_list = [
#     {"path":"<LOCAL_TIMESERIES_ROOT>/hand_crafted_feature/handcrafted_out/b_linear","model_name":"Hand-crafted"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-2/b_linear","model_name":"Chronos-2"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-bolt/b_linear","model_name":"Chronos-Bolt-tiny"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/astromer-2/b_linear","model_name":"Astromer-2"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/falco/starembed_embeddings_falco/b_linear","model_name":"FALCO"},
    
#     {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa_clip/emb/b_linear","model_name":"Full model"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_clip/emb/b_linear","model_name":"CLIP only"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa/emb/b_linear","model_name":"LeJEPA only"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_lejepa_clip/emb/b_linear","model_name":"Numeric only"},
#     {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_lejepa_clip/emb/b_linear","model_name":"Raw only"},
# ]

# text_item = """
# \\begin{table*}[!htbp]
#     \\centering
#     \\caption{Few-shot classification results of the StarEmbed benchmark.}
#     \\label{tab:classificationresfew}
#     \\begin{tabular}{l|cccc|cccc|cccc|cccc}
#         \\hline
#         Model
#         & \\multicolumn{4}{c|}{1 samples per class}
#         & \\multicolumn{4}{c|}{5 samples per class}
#         & \\multicolumn{4}{c|}{20 samples per class}
#         & \\multicolumn{4}{c}{100 samples per class} \\\\
#         \\cline{2-17}
#         & Acc & Rec & Prec & F1
#         & Acc & Rec & Prec & F1
#         & Acc & Rec & Prec & F1
#         & Acc & Rec & Prec & F1 \\\\
#         \\hline"""
# for path_item in path_list:
#     path_this = path_item["path"]
#     name_this = path_item["model_name"]
#     for i in [1,5,20,100]:
#         file_path = glob.glob(path_this+f'/*/n{i}/*.csv')
#         result_df = pd.read_csv(file_path[0])
#         print(result_df)



# text_item += """
#     \\end{tabular}
# \\end{table*}
# """

import pandas as pd
import glob
import os

path_list = [
    {"path":"<LOCAL_TIMESERIES_ROOT>/hand_crafted_feature/handcrafted_out/b_linear","model_name":"Hand-crafted"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-2/b_linear","model_name":"Chronos-2"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/Chronos-bolt/b_linear","model_name":"Chronos-Bolt-tiny"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/astromer-2/b_linear","model_name":"Astromer-2"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/falco/starembed_embeddings_falco/b_linear","model_name":"FALCO"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa_clip/emb/b_linear","model_name":"Full model"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_clip/emb/b_linear","model_name":"CLIP only"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_img_lejepa/emb/b_linear","model_name":"LeJEPA only"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_periodogram_lejepa_clip/emb/b_linear","model_name":"Numeric only"},
    {"path":"<LOCAL_TIMESERIES_ROOT>/lejepa_lc_tokenize_smooth/runs/raw_lejepa_clip/emb/b_linear","model_name":"Raw only"},
]

def format_cell(df, row_label, mean_col, std_col):
    """Extracts mean and std, multiplies by 100, and formats as XX.X ± X.X"""
    # Find the row by checking the first column (index 0)
    row = df[df.iloc[:, 0] == row_label]
    if row.empty:
        return "N/A"
    
    mean_val = row[mean_col].values[0] * 100
    std_val = row[std_col].values[0] * 100
    
    # Format to 3 digits total (usually 2 before dec, 1 after)
    return f"{mean_val:.1f} \\pm {std_val:.1f}"

text_item = r"""
\begin{table*}[!htbp]
    \centering
    \caption{Few-shot classification results of the StarEmbed benchmark.}
    \label{tab:classificationresfew}
    \small
    \begin{tabular}{l|cccc|cccc|cccc|cccc}
        \hline
        Model 
        & \multicolumn{4}{c|}{1 samples per class} 
        & \multicolumn{4}{c|}{5 samples per class} 
        & \multicolumn{4}{c|}{20 samples per class} 
        & \multicolumn{4}{c}{100 samples per class} \\
        \cline{2-17}
        & Acc & Rec & Prec & F1 
        & Acc & Rec & Prec & F1 
        & Acc & Rec & Prec & F1 
        & Acc & Rec & Prec & F1 \\
        \hline"""

for path_item in path_list:
    path_this = path_item["path"]
    name_this = path_item["model_name"]
    
    row_str = f"\n        {name_this}"
    
    for i in [1, 5, 20, 100]:
        # Search for the CSV file in the nested directory structure
        file_pattern = os.path.join(path_this, f'**/n{i}/*.csv')
        files = glob.glob(file_pattern, recursive=True)
        
        if files:
            df = pd.read_csv(files[0])
            
            # Accuracy is in the 'accuracy' row (f1-score_mean/std columns)
            acc = format_cell(df, 'accuracy', 'f1-score_mean', 'f1-score_std')
            # Other metrics are in the 'macro avg' row
            rec = format_cell(df, 'macro avg', 'recall_mean', 'recall_std')
            pre = format_cell(df, 'macro avg', 'precision_mean', 'precision_std')
            f1  = format_cell(df, 'macro avg', 'f1-score_mean', 'f1-score_std')
            
            row_str += f" & ${acc}$ & ${rec}$ & ${pre}$ & ${f1}$"
        else:
            # Handle missing files for specific n-shots
            row_str += " & - & - & - & -"
            
    text_item += row_str + r" \\"

text_item += r"""
        \hline
    \end{tabular}
\end{table*}
"""

print(text_item)