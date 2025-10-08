# import os
# import json
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from scipy.stats import ttest_ind
# from pathlib import Path
# from glob import glob

from __future__ import annotations
import os, json, math
from pathlib import Path
from typing import Iterable, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import HelperServices
SRC_FOLDER = "graphs"  # relative to project root

FEATURE_DIR = Path("graphs")  # Root folder with subfolders 'withMNPs', 'w_oMNPs'
GROUPS = ['withMNPs', 'w_oMNPs']

# def flatten_measures(nested_dict, group_name, graph_id):
#     flat = {
#         "group": group_name,
#         "graph_id": graph_id
#     }
#     for section, values in nested_dict.items():
#         for k, v in values.items():
#             flat[f"{section}_{k}"] = v
#     return flat

# def load_all_features():
#     all_rows = []
#     for group in GROUPS:
#         folder = FEATURE_DIR / group
#         for filepath in glob(str(folder / "*.json")):
#             with open(filepath) as f:
#                 nested = json.load(f)
#             graph_id = os.path.basename(filepath).replace(".json", "")
#             row = flatten_measures(nested, group, graph_id)
#             all_rows.append(row)
#     return pd.DataFrame(all_rows)

# def compare_groups(df, save_plots=False, outdir="results/comparison_plots"):
#     os.makedirs(outdir, exist_ok=True)
#     metrics = [col for col in df.columns if col not in ["group", "graph_id"]]

#     for metric in metrics:
#         data_mnp = df[df["group"] == "mnp"][metric]
#         data_control = df[df["group"] == "control"][metric]

#         # Welch's t-test (does not assume equal variance)
#         t_stat, p_val = ttest_ind(data_mnp, data_control, equal_var=False, nan_policy='omit')

#         print(f"{metric:<35} p = {p_val:.4f} {'*' if p_val < 0.05 else ''}")

#         # Plot
#         if save_plots:
#             plt.figure(figsize=(6, 4))
#             sns.violinplot(x="group", y=metric, data=df, palette="Set2", inner="box")
#             plt.title(f"{metric} (p = {p_val:.3g})")
#             plt.tight_layout()
#             plt.savefig(f"{outdir}/{metric}.png")
#             plt.close()

# def run_analysis():
#     df = load_all_features()
#     print(f"\nLoaded {len(df)} graph feature rows.\n")
#     compare_groups(df, save_plots=True)

# if __name__ == "__main__":
#     run_analysis()

################# Statistical helpers functions ################
def _bh_fdr(pvals: Iterable[float], alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini–Hochberg FDR. Returns (significant_mask, adjusted_pvalues)
    """
    p = np.asarray(list(pvals), dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = np.minimum.accumulate((ranked * n / (np.arange(n) + 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    sig = adj <= alpha
    # map back
    out_adj = np.empty_like(adj)
    out_adj[order] = adj
    out_sig = np.empty_like(sig)
    out_sig[order] = sig
    return out_sig, out_adj

def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """
    Hedges' g with small-sample correction (unbiased Cohen's d).
    """
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return np.nan
    na, nb = a.size, b.size
    sa2, sb2 = a.var(ddof=1), b.var(ddof=1)
    s_pooled = math.sqrt(((na-1)*sa2 + (nb-1)*sb2) / (na + nb - 2)) if (na+nb-2) > 0 else np.nan
    d = (a.mean() - b.mean()) / s_pooled if s_pooled and np.isfinite(s_pooled) else np.nan
    # small-sample correction
    J = 1 - (3 / (4*(na+nb) - 9)) if (na+nb) > 2 else 1.0
    return d * J

class Analysis:
    """
    Compare metrics between two groups of graphs: withMNPs vs w_oMNPs.

    It expects per-graph JSONs shaped like your GraphMetrics output:
      { "global": {...}, "local": {...}, "properties": {...}, "metadata": {...} }

    Usage:
        analyzer = GroupMetricsAnalyzer(project_root=Path(__file__).resolve().parents[1])
        df = analyzer.load_all(include_subfolders=True)
        cont, props = analyzer.compare_groups(save_dir=project_root/"analysis_out")
    """

    def __init__(self,
                 group_dirs: Tuple[str, str] = ("withMNPs", "w_oMNPs"),
                 graphs_dir: str = SRC_FOLDER):
        self.root = Path(__file__).resolve().parents[1]
        self.graphs_root = self.root / graphs_dir
        self.group_with, self.group_w_o = group_dirs  # ("withMNPs", "w_oMNPs")
        self.df: pd.DataFrame | None = None

        # which metrics to test:
        self.continuous_keys = [
            # global
            "global.density",
            "global.average_shortest_path_length",
            "global.global_clustering_coefficient",
            "global.global_efficiency",
            "global.modularity",
            "global.num_clusters",
            # local
            "local.avg_in_degree",
            "local.avg_out_degree",
            "local.num_distributors",
            "local.num_integrators",
            "local.num_hubs",
            # small-world sigma if present:
            "properties.small_world.sigma",
        ]
        self.boolean_property_keys = [
            "properties.small_world.is_small_world",
            "properties.random_like.is_random_like",
            "properties.scale_free.is_scale_free",
            "properties.modular.is_modular",
            "properties.hierarchical.is_hierarchical",
        ]


    ################ I/O functions ################
    def _iter_json_files(self, group: str, include_subfolders: bool=True) -> Iterable[Path]:
        """
        Iterate over all metrics JSON files in the specified group folder.
        If include_subfolders is True, will search recursively.
        """
        base = self.graphs_root / group
        if not base.exists():
            return []
        pattern = "**/*.json" if include_subfolders else "*.json"
        return [p for p in base.glob(pattern) if p.name.startswith("metrics_") and p.suffix.lower() == ".json"]

    def _flatten(self, d: Dict[str, Any], prefix="") -> Dict[str, Any]:
        """
        Recursively flatten a nested dictionary, joining keys with dots.
        E.g. {"a": {"b": 1, "c": 2}, "d": 3} -> {"a.b": 1, "a.c": 2, "d": 3}
        """
        flat = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(self._flatten(v, key))
            else:
                flat[key] = v
        return flat
    
    def load_all(self, include_subfolders: bool = True) -> pd.DataFrame:
        """
        The user has 2 options:
        1) Load all metrics JSON files from both groups into a single DataFrame.
        2) Choose files manually using a file dialog.
    
        include_subfolders: whether to search recursively in subfolders.
        """
        files: List[Path] = []

        print("\nHow do you want to choose files?")
        print(f"  1) load all SRC_FOLDER/{{{self.group_with},{self.group_w_o}}} relevant files")
        print("  2) Pick files via GUI (multi-select)")
        choice = input("Enter 1 or 2 (default 1): ").strip()
        if choice == "1":
            files = self._load_all_auto(include_subfolders)
        else:
            files = self._load_all_manual()

        # de-duplicate & sort
        files = sorted(set(files))
        if not files:
            print("[INFO] No files to load.")
            self.df = pd.DataFrame()
            return self.df

        # read & flatten JSONs
        rows = []
        for metric_json_file in files:
            try:
                data = json.loads(Path(metric_json_file).read_text(encoding="utf-8"))
            except Exception as e:
                print(f"[WARN] Could not read {metric_json_file}: {e}")
                continue

            # trust metadata if present; else infer
            flat = self._flatten(data)
            flat["__file__"] = str(metric_json_file)
            flat["group"] = data.get("metadata", {}).get("recording_type")
            rows.append(flat)

            self.df = pd.DataFrame(rows)
            # Clean obvious non-numerics to NaN for continuous keys
            for col in self.continuous_keys:
                if col in self.df.columns:
                    self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
            # Normalize booleans
            for col in self.boolean_property_keys:
                if col in self.df.columns:
                    self.df[col] = self.df[col].map(lambda x: bool(x) if isinstance(x, (bool, int)) else False)

        print(f"[OK] Loaded {len(self.df)} files "
        f"({(self.df['group']==self.group_with).sum()} {self.group_with}, "
        f"{(self.df['group']==self.group_w_o).sum()} {self.group_w_o})")

        return self.df
            
    
    def _load_all_manual(self) -> list[Path]:
        """
        Open a file dialog to select multiple metrics JSON files manually.
        """
        paths = HelperServices.select_file(
            dir_suffix=SRC_FOLDER,
            file_types=[("Metrics JSON", "metrics_*.json"), ("JSON", "*.json"), ("All files", "*.*")],
            multiple=True
        )
        return [Path(p) for p in paths]
        
    def _load_all_auto(self, include_subfolders: bool) -> list[Path]:
        """
        Automatically find all metrics JSON files in both group folders.
        """
        files = self._iter_json_files(self.group_with, include_subfolders) + \
                self._iter_json_files(self.group_w_o, include_subfolders)
        return files
        
        

    

    ################ Analysis functions ################
    def compare_groups(self, save_dir: str | Path | None = None, alpha: float = 0.05) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.df is None:
            raise RuntimeError("Call load_all() first.")

        df = self.df.copy()
        with_data = df[df["group"] == self.group_with]
        w_o_data = df[df["group"] == self.group_w_o]

        # Continuous metrics — Welch t + Hedges g (+ Mann-Whitney as robustness)
        cont_df = self._compute_continous_metrics(df, with_data, w_o_data, alpha)

        # Binary properties — Fisher exact + difference in proportions
        props_df = self._compute_boolean_properties(df, with_data, w_o_data, alpha)

        # Save?
        if save_dir is not None:
            save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
            if not cont_df.empty: cont_df.to_csv(save_dir / "continuous_metrics_tests.csv", index=False)
            if not props_df.empty: props_df.to_csv(save_dir / "binary_properties_tests.csv", index=False)

        return cont_df, props_df
    

    def _compute_continous_metrics(self, df: pd.DataFrame, with_data: pd.DataFrame, w_o_data: pd.DataFrame, alpha: float) -> pd.DataFrame:
        """
        Compare continuous metrics between groups using Welch's t-test and Hedges' g.
        Also computes Mann–Whitney U as a non-parametric alternative.
        """
        cont_rows = []
        for key in self.continuous_keys:
            if key not in df.columns: 
                continue
            with_for_key = pd.to_numeric(with_data[key], errors="coerce").dropna().values
            w_o_for_key = pd.to_numeric(w_o_data[key], errors="coerce").dropna().values
            if len(with_for_key) == 0 and len(w_o_for_key) == 0:
                continue
            # Welch t-test
            t_stat, p_welch = stats.ttest_ind(with_for_key, w_o_for_key, equal_var=False, nan_policy="omit") if (len(with_for_key)>1 and len(w_o_for_key)>1) else (np.nan, np.nan)
            g = _hedges_g(with_for_key, w_o_for_key)
            # Mann–Whitney U (two-sided), requires at least 1 obs each
            try:
                u_stat, p_mw = stats.mannwhitneyu(with_for_key, w_o_for_key, alternative="two-sided")
            except Exception:
                u_stat, p_mw = (np.nan, np.nan)
            cont_rows.append({
                "metric": key,
                "n_with": len(with_for_key), "mean_with": np.nanmean(with_for_key), "sd_with": np.nanstd(with_for_key, ddof=1),
                "n_without": len(w_o_for_key), "mean_without": np.nanmean(w_o_for_key), "sd_without": np.nanstd(w_o_for_key, ddof=1),
                "diff_mean": (np.nanmean(with_for_key) - np.nanmean(w_o_for_key)),
                "welch_t": t_stat, "p_welch": p_welch,
                "hedges_g": g,
                "mw_U": u_stat, "p_mw": p_mw
            })
        cont_df = pd.DataFrame(cont_rows).sort_values("metric") if cont_rows else pd.DataFrame()

        # FDR within continuous family
        if not cont_df.empty:
            sig_mask, p_adj = _bh_fdr(cont_df["p_welch"].fillna(1.0).values, alpha=alpha)
            cont_df["p_welch_fdr"] = p_adj
            cont_df["significant_fdr"] = sig_mask
        return cont_df

    def _compute_boolean_properties(self, df: pd.DataFrame, with_data: pd.DataFrame, w_o_data: pd.DataFrame, alpha: float) -> pd.DataFrame:
        """
        Compare binary properties between groups using Fisher's exact test and difference in proportions.
        """
        prop_rows = []
        for key in self.boolean_property_keys:
            if key not in df.columns:
                continue
            with_for_key = with_data[key].dropna().astype(bool).values
            w_o_for_key = w_o_data[key].dropna().astype(bool).values
            n_with = with_for_key.size; n_without = w_o_for_key.size
            k_with = int(with_for_key.sum()); k_without = int(w_o_for_key.sum())
            # 2x2:
            table = np.array([[k_with, n_with - k_with],
                                [k_without, n_without - k_without]])
            try:
                _, p_fisher = stats.fisher_exact(table, alternative="two-sided")
            except Exception:
                p_fisher = np.nan
            prop_rows.append({
                "property": key,
                "n_with": n_with, "prop_with": (k_with / n_with) if n_with else np.nan,
                "n_without": n_without, "prop_without": (k_without / n_without) if n_without else np.nan,
                "diff_prop": (k_with / n_with - k_without / n_without) if (n_with and n_without) else np.nan,
                "p_fisher": p_fisher
            })
        props_df = pd.DataFrame(prop_rows).sort_values("property") if prop_rows else pd.DataFrame()

        if not props_df.empty:
            sig_mask, p_adj = _bh_fdr(props_df["p_fisher"].fillna(1.0).values, alpha=alpha)
            props_df["p_fisher_fdr"] = p_adj
            props_df["significant_fdr"] = sig_mask
        return props_df
    




    ################ Plotting functions ################
    @staticmethod
    def _safe_name(key: str) -> str:
        return str(key).replace(".", "_").replace("/", "_").replace(" ", "_")

    @staticmethod
    def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
        """Wilson score interval for binomial proportion."""
        if n == 0:
            return (np.nan, np.nan)
        from scipy.stats import norm
        z = norm.ppf(1 - alpha/2)
        phat = k / n
        denom = 1 + z*z/n
        center = (phat + z*z/(2*n)) / denom
        half = (z * math.sqrt((phat*(1-phat) + z*z/(4*n))/n)) / denom
        return (center - half, center + half)

    def _plot_continuous_metric(self, metric: str, cont_df: pd.DataFrame):
        """Return a matplotlib Figure with box + jitter and a title including p/FDR."""

        if self.df is None:
            raise RuntimeError("Call load_all() first.")
        if metric not in self.df.columns:
            raise ValueError(f"{metric} not found in dataframe.")

        # look up stats row (if available)
        title_extra = ""
        row = cont_df[cont_df["metric"] == metric].iloc[0] if not cont_df.empty and metric in cont_df["metric"].values else None
        if row is not None:
            p = row.get("p_welch", np.nan)
            p_fdr = row.get("p_welch_fdr", np.nan)
            g = row.get("hedges_g", np.nan)
            title_extra = f"\nWelch p={p:.3g}, FDR={p_fdr:.3g}, g={g:.2f}"

        # data by group
        dfp = self.df[["group", metric]].dropna()
        groups = [self.group_with, self.group_w_o]
        data = [dfp[dfp["group"] == g][metric].values for g in groups]

        fig = plt.figure(figsize=(6, 4))
        # Boxplot that also shows the mean
        bp = plt.boxplot(
            data, labels=groups, showfliers=False,
            showmeans=True,
            meanline=False,
            meanprops=dict(marker='D')
        )

        # Jitter the individual points
        for i, arr in enumerate(data, start=1):
            if len(arr):
                x = np.random.normal(i, 0.04, size=len(arr))
                plt.plot(x, arr, 'o', alpha=0.6)   # individual graphs

        # Legend (proxy artists; no colors specified)
        median_proxy = Line2D([0], [0], linestyle='-', linewidth=2, label='Median (box center line)')
        mean_proxy   = Line2D([0], [0], marker='D', linestyle='None', label='Mean')
        points_proxy = Line2D([0], [0], marker='o', linestyle='None', label='Individual graphs')

        plt.legend(handles=[median_proxy, mean_proxy, points_proxy],
                loc='best', frameon=False)
        plt.title(f"{metric}{title_extra}")
        plt.tight_layout()
        return fig

    def _plot_property_metric(self, prop_key: str, props_df: pd.DataFrame):
        """Return a matplotlib Figure with bar + Wilson CI for a binary property."""
        if self.df is None:
            raise RuntimeError("Call load_all() first.")
        if prop_key not in self.df.columns:
            raise ValueError(f"{prop_key} not found in dataframe.")

        row = props_df[props_df["property"] == prop_key].iloc[0] if not props_df.empty and prop_key in props_df["property"].values else None
        title_extra = ""
        if row is not None:
            p = row.get("p_fisher", np.nan)
            p_fdr = row.get("p_fisher_fdr", np.nan)
            title_extra = f"\nFisher p={p:.3g}, FDR={p_fdr:.3g}"

        A = self.df[self.df["group"] == self.group_with][prop_key].dropna().astype(bool).values
        B = self.df[self.df["group"] == self.group_w_o][prop_key].dropna().astype(bool).values
        nA, nB = len(A), len(B)
        kA, kB = int(A.sum()), int(B.sum())
        pA = kA / nA if nA else np.nan
        pB = kB / nB if nB else np.nan
        ciA = self._wilson_ci(kA, nA) if nA else (np.nan, np.nan)
        ciB = self._wilson_ci(kB, nB) if nB else (np.nan, np.nan)

        fig = plt.figure(figsize=(5, 4))
        xs = np.arange(2)
        vals = [pA, pB]
        errs = [[vals[i] - [ciA, ciB][i][0] if not np.isnan(vals[i]) else np.nan for i in range(2)],
                [[ciA, ciB][i][1] - vals[i] if not np.isnan(vals[i]) else np.nan for i in range(2)]]
        yerr = np.array(errs)

        plt.bar(xs, vals)
        plt.xticks(xs, [self.group_with, self.group_w_o])
        plt.ylabel("Proportion True")
        # add error bars (if finite)
        for i in range(2):
            if np.isfinite(vals[i]) and np.isfinite(yerr[0, i]) and np.isfinite(yerr[1, i]):
                plt.errorbar(xs[i], vals[i], yerr=[[yerr[0, i]], [yerr[1, i]]], fmt='none', capsize=4)
        plt.ylim(0, 1)
        plt.title(f"{prop_key}{title_extra}")
        plt.tight_layout()
        return fig

    def plot_all(self,
                cont_df: pd.DataFrame | None,
                props_df: pd.DataFrame | None,
                out_dir: str | Path | None = None,
                show: bool = False):
        """
        Plot every metric that appears in cont_df / props_df.
        Saves PNGs to analysis_out/plots by default.
        """
        out_dir = Path(out_dir) if out_dir else (self.root / "analysis_out" / "plots")
        out_dir.mkdir(parents=True, exist_ok=True)

        # continuous
        if cont_df is not None and not cont_df.empty:
            for metric in cont_df["metric"].tolist():
                try:
                    fig = self._plot_continuous_metric(metric, cont_df)
                    fp = out_dir / f"{self._safe_name(metric)}.png"
                    fig.savefig(fp, dpi=160, bbox_inches="tight")
                    if show: plt.show()
                    plt.close(fig)
                except Exception as e:
                    print(f"[plot-cont] {metric}: {e}")

        # binary properties
        if props_df is not None and not props_df.empty:
            for prop_key in props_df["property"].tolist():
                try:
                    fig = self._plot_property_metric(prop_key, props_df)
                    fp = out_dir / f"{self._safe_name(prop_key)}.png"
                    fig.savefig(fp, dpi=160, bbox_inches="tight")
                    if show: plt.show()
                    plt.close(fig)
                except Exception as e:
                    print(f"[plot-prop] {prop_key}: {e}")





if __name__ == "__main__":
    analyzer = Analysis()
    df = analyzer.load_all(include_subfolders=True)
    cont, props = analyzer.compare_groups(save_dir=analyzer.root/"analysis_out")

    # Plot everything that was tested:
    analyzer.plot_all(cont, props, out_dir=analyzer.root/"analysis_out/plots", show=False)

    print("\nSaved plots to:", analyzer.root/"analysis_out/plots")