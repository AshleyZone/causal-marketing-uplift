from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import OUTPUT_DIR, ensure_directories


def get_uplift_columns(result_df: pd.DataFrame) -> list[str]:
    return [col for col in result_df.columns if col.endswith("_uplift")]


def compute_topk_table(
    result_df: pd.DataFrame,
    uplift_columns: list[str] | None = None,
    k_values: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
) -> pd.DataFrame:
    uplift_columns = uplift_columns or get_uplift_columns(result_df)
    rows = []
    for uplift_column in uplift_columns:
        ranked = result_df.sort_values(uplift_column, ascending=False).reset_index(drop=True)
        for k in k_values:
            n_top = max(1, int(len(ranked) * k))
            top_slice = ranked.iloc[:n_top]
            rows.append(
                {
                    "model": uplift_column.replace("_uplift", ""),
                    "top_k": f"top_{int(k * 100)}%",
                    "n_users": n_top,
                    "avg_true_uplift": top_slice["true_tau"].mean(),
                    "avg_estimated_uplift": top_slice[uplift_column].mean(),
                    "purchase_rate": top_slice["purchase"].mean(),
                    "treatment_rate": top_slice["treatment"].mean(),
                }
            )
    return pd.DataFrame(rows)


def uplift_correlation(result_df: pd.DataFrame) -> pd.DataFrame:
    uplift_cols = get_uplift_columns(result_df)
    rows = []
    for col in uplift_cols:
        corr = result_df[[col, "true_tau"]].corr().iloc[0, 1]
        rows.append({"model": col.replace("_uplift", ""), "correlation_with_true_tau": corr})
    return pd.DataFrame(rows)


def plot_topk_performance(topk_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    topk_labels = list(topk_table["top_k"].drop_duplicates())
    x = np.arange(len(topk_labels))
    for model, model_table in topk_table.groupby("model"):
        model_table = model_table.set_index("top_k").loc[topk_labels].reset_index()
        ax.plot(x, model_table["avg_true_uplift"], marker="o", linewidth=2.0, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(topk_labels)
    ax.set_ylabel("Average true uplift")
    ax.set_title("Top-k Uplift Performance by Model")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "topk_uplift_performance.png", dpi=300)
    plt.close(fig)


def plot_cumulative_uplift(result_df: pd.DataFrame, uplift_columns: list[str] | None = None) -> None:
    uplift_columns = uplift_columns or get_uplift_columns(result_df)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for uplift_column in uplift_columns:
        ranked = result_df.sort_values(uplift_column, ascending=False).reset_index(drop=True)
        population_share = np.arange(1, len(ranked) + 1) / len(ranked)
        cumulative_true_uplift = ranked["true_tau"].cumsum() / ranked["true_tau"].sum()
        ax.plot(
            population_share,
            cumulative_true_uplift,
            linewidth=2.0,
            label=uplift_column.replace("_uplift", ""),
        )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, label="Random targeting")
    ax.set_xlabel("Targeted population share")
    ax.set_ylabel("Captured true uplift share")
    ax.set_title("Cumulative Uplift Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cumulative_uplift_curve.png", dpi=300)
    plt.close(fig)


def plot_uplift_distribution(result_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for uplift_column in get_uplift_columns(result_df):
        ax.hist(
            result_df[uplift_column],
            bins=40,
            alpha=0.42,
            label=uplift_column.replace("_uplift", ""),
        )
    ax.set_xlabel("Estimated uplift")
    ax.set_ylabel("Number of users")
    ax.set_title("Estimated Uplift Distribution")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "uplift_distribution.png", dpi=300)
    plt.close(fig)


def evaluate_and_save(result_df: pd.DataFrame, uplift_column: str | None = None) -> pd.DataFrame:
    ensure_directories()
    uplift_columns = [uplift_column] if uplift_column else get_uplift_columns(result_df)
    topk_table = compute_topk_table(result_df, uplift_columns=uplift_columns)
    correlations = uplift_correlation(result_df)

    result_df.to_csv(OUTPUT_DIR / "uplift_result.csv", index=False)
    topk_table.to_csv(OUTPUT_DIR / "topk_uplift_table.csv", index=False)
    correlations.to_csv(OUTPUT_DIR / "model_correlation.csv", index=False)

    plot_topk_performance(topk_table)
    plot_cumulative_uplift(result_df, uplift_columns=uplift_columns)
    plot_uplift_distribution(result_df)
    return correlations


def main() -> None:
    result_path = OUTPUT_DIR / "uplift_result.csv"
    if not result_path.exists():
        raise FileNotFoundError("Run python src/train_uplift_models.py before standalone evaluation.")
    result_df = pd.read_csv(result_path)
    correlations = evaluate_and_save(result_df)
    print("Correlation with true uplift:")
    print(correlations.to_string(index=False))


if __name__ == "__main__":
    main()
