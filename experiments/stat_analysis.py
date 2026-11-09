import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats


def analyze_ablation_results(results_dir: str = "results"):
    res_path = Path(results_dir)
    if not res_path.exists():
        print(f"Direktori {results_dir} tidak ditemukan.")
        return

    csv_files = list(res_path.glob("*.csv"))
    if not csv_files:
        print("Tidak ada file CSV hasil benchmark di dalam direktori results/.")
        return

    summaries = []
    for file in sorted(csv_files):
        df = pd.read_csv(file)
        rewards = df["cum_reward"].to_numpy()
        n = len(rewards)
        mean_r = float(np.mean(rewards))
        se_r = float(np.std(rewards, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        win_rate = float(df["win"].mean() * 100.0)
        death_rate = float(df["death"].mean() * 100.0)
        dt_mean = float(df["dt_mean_ms"].mean())
        dt_p95 = float(np.percentile(df["dt_p95_ms"], 95))
        dt_max = float(df["dt_max_ms"].max())

        summaries.append({
            "agent_layout": file.stem,
            "episodes": n,
            "mean_reward": mean_r,
            "se_reward": se_r,
            "win_rate": win_rate,
            "death_rate": death_rate,
            "dt_mean": dt_mean,
            "dt_p95": dt_p95,
            "dt_max": dt_max
        })

    summary_df = pd.DataFrame(summaries)
    print("\n" + "="*80)
    print(" TABEL RINGKASAN EKSPERIMEN IEEE PAPER (Ablation & Performance Matrix)")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)

    # Contoh Paired/Welch Test antara E1 (Baseline) dan E5 (Proposed Method) jika file tersedia
    layouts = ["smallClassic", "mediumClassic"]
    for lay in layouts:
        f_base = res_path / f"E1_NoFSM_Manual_D2_{lay}.csv"
        f_prop = res_path / f"E5_P3_Adaptive_Learned_FSM_{lay}.csv"
        if f_base.exists() and f_prop.exists():
            df_b = pd.read_csv(f_base).sort_values("episode")
            df_p = pd.read_csv(f_prop).sort_values("episode")
            r_b = df_b["cum_reward"].to_numpy()
            r_p = df_p["cum_reward"].to_numpy()

            welch_t, welch_p = stats.ttest_ind(r_p, r_b, equal_var=False)
            paired_t, paired_p = stats.ttest_rel(r_p, r_b)
            wilcox_stat, wilcox_p = stats.wilcoxon(r_p, r_b)

            print(f"\nUji Statistik Komparatif ({lay}): E1 (Baseline) vs E5 (Proposed P3)")
            print(f"  - Welch's t-test p-value   : {welch_p:.5f} (Significant: {welch_p < 0.05})")
            print(f"  - Paired t-test p-value    : {paired_p:.5f} (Significant: {paired_p < 0.05})")
            print(f"  - Wilcoxon signed-rank p   : {wilcox_p:.5f} (Significant: {wilcox_p < 0.05})")


if __name__ == "__main__":
    analyze_ablation_results()