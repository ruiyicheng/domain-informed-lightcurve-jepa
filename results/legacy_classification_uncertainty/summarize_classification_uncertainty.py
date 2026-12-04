#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
METHODS = ["MLP", "k-NN", "Logistic", "Random Forest"]
METRICS = [
    ("Acc", "accuracy"),
    ("Rec", "recall_macro"),
    ("Prec", "precision_macro"),
    ("F1", "macro_f1"),
]


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def read_report(path: Path) -> dict[str, float]:
    df = pd.read_csv(path, index_col=0)
    return {
        "accuracy": float(df.loc["accuracy", "f1-score"]),
        "recall_macro": float(df.loc["macro avg", "recall"]),
        "precision_macro": float(df.loc["macro avg", "precision"]),
        "macro_f1": float(df.loc["macro avg", "f1-score"]),
    }


def read_mlp_report(seed_dir: Path) -> Path:
    summary = pd.read_csv(seed_dir / "mlp" / "sweep_summary.csv")
    if summary.empty:
        raise ValueError(f"Empty MLP summary: {seed_dir}")
    log_dir = Path(summary.sort_values(["best_val_loss", "test_loss"], ascending=True).iloc[0]["log_dir"])
    report = log_dir / "metrics_report.csv"
    if not report.exists():
        raise FileNotFoundError(report)
    return report


def collect() -> pd.DataFrame:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for row in manifest["rows"]:
        label = row["label"]
        for seed in manifest["seeds"]:
            seed_dir = ROOT / "raw" / slug(label) / f"seed{seed}"
            paths = {
                "MLP": read_mlp_report(seed_dir),
                "k-NN": seed_dir / "knn_metrics_report.csv",
                "Logistic": seed_dir / "logistic_metrics_report.csv",
                "Random Forest": seed_dir / "rf_metrics_report.csv",
            }
            for method, path in paths.items():
                vals = read_report(path)
                records.append({"Model": label, "Seed": seed, "Method": method, **vals})
    return pd.DataFrame(records)


def build_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, tuple[float, float]]]]:
    means = []
    uncert = []
    stats: dict[str, dict[str, tuple[float, float]]] = {}
    for model in df["Model"].drop_duplicates():
        mean_row = {"Model": model}
        uncert_row = {"Model": model}
        stats[model] = {}
        sub_model = df[df["Model"] == model]
        for method in METHODS:
            sub = sub_model[sub_model["Method"] == method]
            for display, col in METRICS:
                values = sub[col].to_numpy(dtype=float) * 100.0
                key = f"{method} {display}"
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=1))
                stats[model][key] = (mean, std)
                mean_row[key] = f"{mean:.1f}"
                uncert_row[key] = f"{mean:.1f} $\\pm$ {std:.1f}"
        means.append(mean_row)
        uncert.append(uncert_row)
    return pd.DataFrame(means), pd.DataFrame(uncert), stats


def rank_keys(stats: dict[str, dict[str, tuple[float, float]]]) -> dict[str, dict[str, str]]:
    model_names = list(stats)
    keys = [f"{method} {display}" for method in METHODS for display, _ in METRICS]
    marks: dict[str, dict[str, str]] = {model: {} for model in model_names}
    for key in keys:
        ranked = sorted(model_names, key=lambda model: stats[model][key][0], reverse=True)
        if ranked:
            marks[ranked[0]][key] = "best"
        if len(ranked) > 1:
            marks[ranked[1]][key] = "second"
    return marks


def apply_rank_markup(value: str, mark: str | None) -> str:
    if mark == "best":
        return f"\\textbf{{{value}}}"
    if mark == "second":
        return f"\\underline{{{value}}}"
    return value


def to_latex_rows(table: pd.DataFrame, marks: dict[str, dict[str, str]] | None = None) -> str:
    lines = []
    for _, row in table.iterrows():
        model = str(row["Model"])
        vals = [model]
        for method in METHODS:
            for display, _ in METRICS:
                key = f"{method} {display}"
                value = str(row[key])
                mark = marks.get(model, {}).get(key) if marks else None
                vals.append(apply_rank_markup(value, mark))
        lines.append(" & ".join(vals) + r" \\")
    return "\n".join(lines)


def main() -> None:
    df = collect()
    df.to_csv(ROOT / "per_seed_all_methods.csv", index=False)
    mean_table, uncertainty_table, stats = build_tables(df)
    marks = rank_keys(stats)
    mean_table.to_csv(ROOT / "mean_table.csv", index=False)
    uncertainty_table.to_csv(ROOT / "uncertainty_table.csv", index=False)
    (ROOT / "mean_table_latex_rows.tex").write_text(to_latex_rows(mean_table) + "\n", encoding="utf-8")
    (ROOT / "uncertainty_table_latex_rows.tex").write_text(to_latex_rows(uncertainty_table) + "\n", encoding="utf-8")
    (ROOT / "mean_table_latex_rows_ranked.tex").write_text(to_latex_rows(mean_table, marks) + "\n", encoding="utf-8")
    (ROOT / "uncertainty_table_latex_rows_ranked.tex").write_text(
        to_latex_rows(uncertainty_table, marks) + "\n",
        encoding="utf-8",
    )

    print("MEAN TABLE")
    print(to_latex_rows(mean_table, marks))
    print()
    print("UNCERTAINTY TABLE")
    print(to_latex_rows(uncertainty_table, marks))


if __name__ == "__main__":
    main()
