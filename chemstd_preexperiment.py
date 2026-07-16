from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from chembl_structure_pipeline import standardizer as chembl_standardizer
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


DATASETS = {
    "bace": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        "smiles_col": "mol",
        "target_col": "Class",
        "task": "classification",
    },
    "bbbp": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "smiles_col": "smiles",
        "target_col": "p_np",
        "task": "classification",
    },
    "clintox_ct_tox": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz",
        "smiles_col": "smiles",
        "target_col": "CT_TOX",
        "task": "classification",
    },
    "delaney": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
        "task": "regression",
    },
    "lipophilicity": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp",
        "task": "regression",
    },
    "sampl": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
        "smiles_col": "smiles",
        "target_col": "expt",
        "task": "regression",
    },
    "sider_hepatobiliary": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/sider.csv.gz",
        "smiles_col": "smiles",
        "target_col": "Hepatobiliary disorders",
        "task": "classification",
    },
}


@dataclass(frozen=True)
class Profile:
    name: str
    fn: Callable[[Chem.Mol], Chem.Mol]


def raw_profile(mol: Chem.Mol) -> Chem.Mol:
    return Chem.Mol(mol)


def rdkit_cleanup_profile(mol: Chem.Mol) -> Chem.Mol:
    return rdMolStandardize.Cleanup(Chem.Mol(mol))


def rdkit_parent_profile(mol: Chem.Mol) -> Chem.Mol:
    cleaned = rdMolStandardize.Cleanup(Chem.Mol(mol))
    return rdMolStandardize.ChargeParent(rdMolStandardize.FragmentParent(cleaned))


def rdkit_tautomer_profile(mol: Chem.Mol) -> Chem.Mol:
    parent = rdkit_parent_profile(mol)
    return rdMolStandardize.TautomerParent(parent)


def chembl_parent_profile(mol: Chem.Mol) -> Chem.Mol:
    standardized = chembl_standardizer.standardize_mol(Chem.Mol(mol))
    parent, _ = chembl_standardizer.get_parent_mol(standardized)
    return parent


PROFILES = [
    Profile("raw", raw_profile),
    Profile("rdkit_cleanup", rdkit_cleanup_profile),
    Profile("rdkit_parent", rdkit_parent_profile),
    Profile("rdkit_tautomer", rdkit_tautomer_profile),
    Profile("chembl_parent", chembl_parent_profile),
]

N_SPLITS = 10
TEST_SIZE = 0.2
CLASSIFIER_TREES = 80
REGRESSOR_TREES = 120
MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
RDLogger.DisableLog("rdApp.*")
MODEL_FAMILIES = ("random_forest", "linear")


def ensure_dirs(root: Path, output_dir: Path) -> tuple[Path, Path]:
    dataset_dir = root / "work" / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return dataset_dir, output_dir


def load_dataset(name: str, cfg: dict, dataset_dir: Path) -> pd.DataFrame:
    path = dataset_dir / f"{name}.csv"
    if not path.exists():
        frame = pd.read_csv(cfg["url"])
        frame.to_csv(path, index=False)
    return pd.read_csv(path)


def canonical_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def apply_profile(smiles: str, profile: Profile) -> tuple[str | None, str | None]:
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None, None
        raw = canonical_smiles(mol)
        standardized = profile.fn(mol)
        return raw, canonical_smiles(standardized)
    except Exception:
        return None, None


@lru_cache(maxsize=50000)
def scaffold_for_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaffold or smiles


@lru_cache(maxsize=50000)
def fp_array(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = MORGAN_GENERATOR.GetFingerprint(mol)
    arr = np.zeros((MORGAN_GENERATOR.GetOptions().fpSize,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def feature_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    fps = [fp_array(s) for s in df["std_smiles"]]
    valid_mask = np.array([fp is not None for fp in fps], dtype=bool)
    filtered = df.loc[valid_mask].copy().reset_index(drop=True)
    if filtered.empty:
        filtered["features"] = []
        return filtered, int((~valid_mask).sum())
    filtered["features"] = [fp for fp in fps if fp is not None]
    return filtered, int((~valid_mask).sum())


def aggregate_for_quality(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, dict]:
    grouped = df.groupby("std_smiles", dropna=True)
    duplicate_rows = int(len(df) - grouped.ngroups)

    if task == "classification":
        label_counts = grouped["target"].nunique()
        conflicting_groups = label_counts[label_counts > 1]
        clean = df[~df["std_smiles"].isin(conflicting_groups.index)].copy()
        dedup = clean.groupby("std_smiles", as_index=False).agg(target=("target", "first"))
        stats = {
            "duplicate_rows_removed": duplicate_rows,
            "conflicting_duplicate_groups": int(conflicting_groups.shape[0]),
            "rows_dropped_for_label_conflict": int(df.shape[0] - clean.shape[0]),
        }
        return dedup, stats

    spread = grouped["target"].agg(["count", "min", "max"])
    multi_measure = spread[spread["count"] > 1]
    dedup = grouped["target"].mean().reset_index()
    stats = {
        "duplicate_rows_removed": duplicate_rows,
        "duplicate_groups_with_multiple_measurements": int(multi_measure.shape[0]),
        "median_duplicate_range": float((multi_measure["max"] - multi_measure["min"]).median()) if not multi_measure.empty else 0.0,
    }
    return dedup, stats


def evaluate_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    task: str,
    seed: int,
    model_family: str,
) -> dict | None:
    train_df, train_feature_drops = feature_filter(train_df)
    test_df, test_feature_drops = feature_filter(test_df)
    if len(train_df) < 50 or len(test_df) < 20:
        return None

    X_train = np.vstack(train_df["features"].to_numpy()).astype(np.float32, copy=False)
    X_test = np.vstack(test_df["features"].to_numpy()).astype(np.float32, copy=False)
    y_train = train_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    if task == "classification":
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            return None
        if model_family == "random_forest":
            model = RandomForestClassifier(
                n_estimators=CLASSIFIER_TREES,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced",
                min_samples_leaf=2,
            )
        else:
            model = LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            )
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        return {
            "roc_auc": roc_auc_score(y_test, probs),
            "average_precision": average_precision_score(y_test, probs),
            "train_feature_drops": train_feature_drops,
            "test_feature_drops": test_feature_drops,
            "train_rows_used": int(len(train_df)),
            "test_rows_used": int(len(test_df)),
        }

    if model_family == "random_forest":
        model = RandomForestRegressor(
            n_estimators=REGRESSOR_TREES,
            random_state=seed,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    else:
        model = Ridge(alpha=1.0, random_state=seed)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": r2_score(y_test, preds),
        "train_feature_drops": train_feature_drops,
        "test_feature_drops": test_feature_drops,
        "train_rows_used": int(len(train_df)),
        "test_rows_used": int(len(test_df)),
    }


def summarize_metric_folds(folds: list[dict]) -> dict:
    if not folds:
        return {"folds_used": 0}
    summary = {"folds_used": len(folds)}
    for key in folds[0]:
        values = [fold[key] for fold in folds]
        summary[key] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
        summary[f"{key}_ci95"] = float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return summary


def evaluate_resplit(df: pd.DataFrame, task: str, model_family: str, n_splits: int) -> dict:
    dedup, quality_stats = aggregate_for_quality(df[["std_smiles", "target"]], task)
    dedup["scaffold"] = dedup["std_smiles"].map(scaffold_for_smiles)
    unique_groups = np.unique(dedup["scaffold"].to_numpy())
    if len(dedup) < 50 or unique_groups.shape[0] < 10:
        metrics = {"folds_used": 0}
    else:
        splitter = GroupShuffleSplit(n_splits=n_splits, test_size=TEST_SIZE, random_state=42)
        folds = []
        for fold_id, (train_idx, test_idx) in enumerate(
            splitter.split(dedup, groups=dedup["scaffold"].to_numpy()),
            start=1,
        ):
            train_df = dedup.iloc[train_idx].copy()
            test_df = dedup.iloc[test_idx].copy()
            fold_metrics = evaluate_split(train_df, test_df, task, seed=fold_id, model_family=model_family)
            if fold_metrics is not None:
                folds.append(fold_metrics)
        metrics = summarize_metric_folds(folds)

    result = {
        "eval_mode": "resplit_after_standardization",
        "rows_after_dedup": int(dedup.shape[0]),
        "cross_split_collision_groups": 0,
        "cross_split_rows_dropped": 0,
    }
    result.update(quality_stats)
    result.update(metrics)
    return result


def make_raw_fold_maps(df: pd.DataFrame, n_splits: int) -> list[dict[str, str]]:
    raw_unique = df[["raw_canonical_smiles"]].drop_duplicates().copy()
    raw_unique["scaffold"] = raw_unique["raw_canonical_smiles"].map(scaffold_for_smiles)
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=TEST_SIZE, random_state=42)

    assignments = []
    for train_idx, test_idx in splitter.split(raw_unique, groups=raw_unique["scaffold"].to_numpy()):
        fold_map = {smiles: "train" for smiles in raw_unique.iloc[train_idx]["raw_canonical_smiles"]}
        fold_map.update({smiles: "test" for smiles in raw_unique.iloc[test_idx]["raw_canonical_smiles"]})
        assignments.append(fold_map)
    return assignments


def aggregate_fixed_partition(partition_df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, int]:
    if partition_df.empty:
        return partition_df.copy(), 0
    grouped = partition_df.groupby("std_smiles", dropna=True)
    if task == "classification":
        label_counts = grouped["target"].nunique()
        conflicting = label_counts[label_counts > 1].index
        clean = partition_df[~partition_df["std_smiles"].isin(conflicting)].copy()
        dedup = clean.groupby("std_smiles", as_index=False).agg(target=("target", "first"))
        return dedup, int(partition_df.shape[0] - clean.shape[0])

    dedup = grouped["target"].mean().reset_index()
    return dedup, 0


def evaluate_fixed_raw(df: pd.DataFrame, task: str, model_family: str, n_splits: int) -> dict:
    fold_maps = make_raw_fold_maps(df, n_splits)
    fold_metrics = []
    collision_groups = []
    collision_rows = []
    label_conflict_rows = []

    for fold_id, fold_map in enumerate(fold_maps, start=1):
        assigned = df.copy()
        assigned["partition"] = assigned["raw_canonical_smiles"].map(fold_map)
        assigned = assigned.dropna(subset=["partition"]).copy()

        group_partitions = assigned.groupby("std_smiles")["partition"].nunique()
        leaking_groups = set(group_partitions[group_partitions > 1].index)
        collision_groups.append(int(len(leaking_groups)))
        collision_rows.append(int(assigned["std_smiles"].isin(leaking_groups).sum()))

        clean = assigned[~assigned["std_smiles"].isin(leaking_groups)].copy()
        train_df, train_conflicts = aggregate_fixed_partition(clean[clean["partition"] == "train"], task)
        test_df, test_conflicts = aggregate_fixed_partition(clean[clean["partition"] == "test"], task)
        label_conflict_rows.append(train_conflicts + test_conflicts)

        fold_metric = evaluate_split(train_df, test_df, task, seed=fold_id, model_family=model_family)
        if fold_metric is not None:
            fold_metrics.append(fold_metric)

    metrics = summarize_metric_folds(fold_metrics)
    return {
        "eval_mode": "fixed_raw_split",
        "rows_after_dedup": np.nan,
        "cross_split_collision_groups": float(np.mean(collision_groups)) if collision_groups else 0.0,
        "cross_split_rows_dropped": float(np.mean(collision_rows)) if collision_rows else 0.0,
        "rows_dropped_for_label_conflict": float(np.mean(label_conflict_rows)) if label_conflict_rows else 0.0,
        "duplicate_rows_removed": np.nan,
        "conflicting_duplicate_groups": np.nan,
        "duplicate_groups_with_multiple_measurements": np.nan,
        "median_duplicate_range": np.nan,
        **metrics,
    }


def analyze_dataset(
    name: str,
    cfg: dict,
    dataset_dir: Path,
    profiles: list[Profile],
    model_families: list[str],
    n_splits: int,
) -> tuple[list[dict], list[pd.DataFrame]]:
    base = load_dataset(name, cfg, dataset_dir)
    frame = pd.DataFrame(
        {
            "input_smiles": base[cfg["smiles_col"]].astype(str),
            "target": base[cfg["target_col"]],
        }
    ).dropna(subset=["target"])

    if cfg["task"] == "classification":
        frame["target"] = frame["target"].astype(int)
    else:
        frame["target"] = frame["target"].astype(float)

    results = []
    processed_frames = []

    for profile in profiles:
        profiled = frame.copy()
        pairs = profiled["input_smiles"].map(lambda smi: apply_profile(smi, profile))
        profiled[["raw_canonical_smiles", "std_smiles"]] = pd.DataFrame(pairs.tolist(), index=profiled.index)
        valid = profiled.dropna(subset=["raw_canonical_smiles", "std_smiles"]).copy()
        valid["changed_by_profile"] = valid["raw_canonical_smiles"] != valid["std_smiles"]

        base_info = {
            "dataset": name,
            "task": cfg["task"],
            "profile": profile.name,
            "rows_total": int(profiled.shape[0]),
            "rows_valid": int(valid.shape[0]),
            "rows_invalid": int(profiled.shape[0] - valid.shape[0]),
            "rows_changed_by_profile": int(valid["changed_by_profile"].sum()),
            "unique_raw_molecules": int(valid["raw_canonical_smiles"].nunique()),
            "unique_standardized_molecules": int(valid["std_smiles"].nunique()),
        }

        for model_family in model_families:
            resplit_result = evaluate_resplit(valid, cfg["task"], model_family=model_family, n_splits=n_splits)
            fixed_result = evaluate_fixed_raw(valid, cfg["task"], model_family=model_family, n_splits=n_splits)
            for mode_result in [resplit_result, fixed_result]:
                combined = dict(base_info)
                combined["model_family"] = model_family
                combined.update(mode_result)
                results.append(combined)

        processed = valid.copy()
        processed["dataset"] = name
        processed["profile"] = profile.name
        processed_frames.append(processed)

    return results, processed_frames


def metric_ci(row: pd.Series, metric: str) -> float:
    return float(row.get(f"{metric}_ci95", 0.0) or 0.0)


def delta_ci(row_a: pd.Series, row_b: pd.Series, metric: str) -> float:
    return float(np.sqrt(metric_ci(row_a, metric) ** 2 + metric_ci(row_b, metric) ** 2))


def build_analysis_tables(results_df: pd.DataFrame, output_dir: Path, model_families: list[str]) -> None:
    rows = []
    for model_family in model_families:
        for dataset, group in results_df[results_df["model_family"] == model_family].groupby("dataset"):
            task = group["task"].iloc[0]
            metric = "roc_auc" if task == "classification" else "rmse"
            raw_resplit = group[(group["profile"] == "raw") & (group["eval_mode"] == "resplit_after_standardization")].iloc[0]
            raw_fixed = group[(group["profile"] == "raw") & (group["eval_mode"] == "fixed_raw_split")].iloc[0]
            resplit_group = group[group["eval_mode"] == "resplit_after_standardization"]
            fixed_group = group[group["eval_mode"] == "fixed_raw_split"]
            if task == "classification":
                best_resplit = resplit_group.sort_values(metric, ascending=False).iloc[0]
                best_fixed = fixed_group.sort_values(metric, ascending=False).iloc[0]
                resplit_delta = best_resplit[metric] - raw_resplit[metric]
                fixed_delta = best_fixed[metric] - raw_fixed[metric]
            else:
                best_resplit = resplit_group.sort_values(metric, ascending=True).iloc[0]
                best_fixed = fixed_group.sort_values(metric, ascending=True).iloc[0]
                resplit_delta = raw_resplit[metric] - best_resplit[metric]
                fixed_delta = raw_fixed[metric] - best_fixed[metric]

            rows.append(
                {
                    "dataset": dataset,
                    "task": task,
                    "model_family": model_family,
                    "best_profile_resplit": best_resplit["profile"],
                    "best_profile_fixed": best_fixed["profile"],
                    "resplit_effect": float(resplit_delta),
                    "fixed_effect": float(fixed_delta),
                    "resplit_effect_ci95": delta_ci(best_resplit, raw_resplit, metric),
                    "fixed_effect_ci95": delta_ci(best_fixed, raw_fixed, metric),
                    "effect_retention_ratio": float(fixed_delta / resplit_delta) if abs(resplit_delta) >= 0.005 else np.nan,
                    "best_fixed_collision_groups": float(best_fixed["cross_split_collision_groups"]),
                    "best_fixed_collision_rows": float(best_fixed["cross_split_rows_dropped"]),
                    "best_fixed_label_conflict_rows": float(best_fixed["rows_dropped_for_label_conflict"]),
                }
            )

    summary_df = pd.DataFrame(rows).sort_values(["model_family", "dataset"]).reset_index(drop=True)
    summary_df.to_csv(output_dir / "analysis_effect_summary.csv", index=False)

    md_lines = [
        "# Analysis Summary Tables",
        "",
        "## Best Profile Shift By Dataset",
        "",
        "| Dataset | Task | Model | Best profile after resplit | Effect after resplit | Best profile under fixed raw split | Effect under fixed raw split | Collision rows dropped |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        md_lines.append(
            f"| {row['dataset']} | {row['task']} | {row['model_family']} | {row['best_profile_resplit']} | "
            f"{row['resplit_effect']:.4f} +/- {row['resplit_effect_ci95']:.4f} | {row['best_profile_fixed']} | "
            f"{row['fixed_effect']:.4f} +/- {row['fixed_effect_ci95']:.4f} | "
            f"{row['best_fixed_collision_rows']:.1f} |"
        )
    (output_dir / "analysis_summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    integrity = summary_df[
        (summary_df["resplit_effect"].abs() > 0.005)
        | (summary_df["fixed_effect"].abs() > 0.005)
        | (summary_df["best_fixed_collision_rows"] > 0)
        | (summary_df["best_fixed_label_conflict_rows"] > 0)
    ].copy()
    integrity.to_csv(output_dir / "split_integrity_table.csv", index=False)
    table_lines = [
        "# Split-integrity and effect-shrinkage table",
        "",
        "| Dataset | Model | Resplit profile | Fixed profile | Resplit effect | Fixed effect | Retention | Collision groups | Collision rows | Label-conflict rows |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in integrity.iterrows():
        retention = "" if pd.isna(row["effect_retention_ratio"]) else f"{row['effect_retention_ratio']:.2f}"
        table_lines.append(
            f"| {row['dataset']} | {row['model_family']} | {row['best_profile_resplit']} | {row['best_profile_fixed']} | "
            f"{row['resplit_effect']:.4f} +/- {row['resplit_effect_ci95']:.4f} | "
            f"{row['fixed_effect']:.4f} +/- {row['fixed_effect_ci95']:.4f} | "
            f"{retention} | {row['best_fixed_collision_groups']:.1f} | "
            f"{row['best_fixed_collision_rows']:.1f} | {row['best_fixed_label_conflict_rows']:.1f} |"
        )
    (output_dir / "split_integrity_table.md").write_text("\n".join(table_lines) + "\n", encoding="utf-8")


def build_profile_stage_ablation(results_df: pd.DataFrame, output_dir: Path) -> None:
    stage_pairs = [
        ("cleanup_vs_raw", "raw", "rdkit_cleanup"),
        ("parent_vs_cleanup", "rdkit_cleanup", "rdkit_parent"),
        ("tautomer_vs_parent", "rdkit_parent", "rdkit_tautomer"),
        ("chembl_vs_rdkit_parent", "rdkit_parent", "chembl_parent"),
    ]
    rows = []
    for (dataset, model_family, eval_mode), group in results_df.groupby(["dataset", "model_family", "eval_mode"]):
        task = group["task"].iloc[0]
        metric = "roc_auc" if task == "classification" else "rmse"
        by_profile = group.set_index("profile")
        for stage, before, after in stage_pairs:
            if before not in by_profile.index or after not in by_profile.index:
                continue
            before_row = by_profile.loc[before]
            after_row = by_profile.loc[after]
            if task == "classification":
                effect_delta = after_row[metric] - before_row[metric]
            else:
                effect_delta = before_row[metric] - after_row[metric]
            rows.append(
                {
                    "dataset": dataset,
                    "task": task,
                    "model_family": model_family,
                    "eval_mode": eval_mode,
                    "stage": stage,
                    "before_profile": before,
                    "after_profile": after,
                    "rows_changed_delta": float(after_row["rows_changed_by_profile"] - before_row["rows_changed_by_profile"]),
                    "unique_molecules_delta": float(after_row["unique_standardized_molecules"] - before_row["unique_standardized_molecules"]),
                    "label_conflict_rows_delta": float(after_row["rows_dropped_for_label_conflict"] - before_row["rows_dropped_for_label_conflict"]),
                    "cross_split_rows_delta": float(after_row["cross_split_rows_dropped"] - before_row["cross_split_rows_dropped"]),
                    "effect_delta": float(effect_delta),
                    "effect_delta_ci95": delta_ci(after_row, before_row, metric),
                }
            )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(output_dir / "profile_stage_ablation.csv", index=False)

    composition = (
        ablation_df[
            (ablation_df["model_family"] == "random_forest")
            & (ablation_df["eval_mode"] == "resplit_after_standardization")
        ]
        .groupby("stage", as_index=False)
        .agg(
            mean_rows_changed_delta=("rows_changed_delta", "mean"),
            mean_unique_molecules_delta=("unique_molecules_delta", "mean"),
            max_label_conflict_rows_delta=("label_conflict_rows_delta", "max"),
        )
    )
    fixed = (
        ablation_df[
            (ablation_df["model_family"] == "random_forest")
            & (ablation_df["eval_mode"] == "fixed_raw_split")
        ]
        .groupby("stage", as_index=False)
        .agg(
            mean_cross_split_rows_delta=("cross_split_rows_delta", "mean"),
            max_cross_split_rows_delta=("cross_split_rows_delta", "max"),
            mean_effect_delta=("effect_delta", "mean"),
        )
    )
    stage_summary = composition.merge(fixed, on="stage", how="outer")
    stage_summary.to_csv(output_dir / "profile_stage_ablation_summary.csv", index=False)

    lines = [
        "# Profile-stage ablation",
        "",
        "## Stage summary",
        "",
        "| Stage | Mean row-change delta | Mean unique-molecule delta | Max label-conflict delta | Mean fixed-split collision-row delta | Max fixed-split collision-row delta | Mean fixed-split effect delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in stage_summary.iterrows():
        lines.append(
            f"| {row['stage']} | {row['mean_rows_changed_delta']:.1f} | {row['mean_unique_molecules_delta']:.1f} | "
            f"{row['max_label_conflict_rows_delta']:.1f} | {row['mean_cross_split_rows_delta']:.1f} | "
            f"{row['max_cross_split_rows_delta']:.1f} | {row['mean_effect_delta']:.4f} |"
        )
    sensitive = ablation_df[
        (ablation_df["model_family"] == "random_forest")
        & (ablation_df["eval_mode"] == "fixed_raw_split")
        & (
            (ablation_df["cross_split_rows_delta"].abs() > 1)
            | (ablation_df["label_conflict_rows_delta"].abs() > 5)
            | (ablation_df["effect_delta"].abs() > 0.01)
        )
    ].copy()
    lines.extend(
        [
            "",
            "## Sensitive fixed-split stage rows",
            "",
            "| Dataset | Stage | Cross-split row delta | Label-conflict row delta | Effect delta | Effect delta CI95 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in sensitive.sort_values(["dataset", "stage"]).iterrows():
        lines.append(
            f"| {row['dataset']} | {row['stage']} | {row['cross_split_rows_delta']:.1f} | "
            f"{row['label_conflict_rows_delta']:.1f} | {row['effect_delta']:.4f} | {row['effect_delta_ci95']:.4f} |"
        )
    (output_dir / "profile_stage_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit molecular benchmark sensitivity to structure standardization.")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="Number of scaffold split draws.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS), help="Datasets to run.")
    parser.add_argument("--profiles", nargs="+", choices=[p.name for p in PROFILES], default=[p.name for p in PROFILES], help="Profiles to run.")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_FAMILIES), default=list(MODEL_FAMILIES), help="Model families to run.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts") / "preexperiment", help="Output directory.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a small reproducibility smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    if args.smoke_test:
        args.datasets = ["bbbp"]
        args.profiles = ["raw", "rdkit_cleanup"]
        args.models = ["linear"]
        args.n_splits = 1
        args.output_dir = Path("artifacts") / "smoke_test"

    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    dataset_dir, output_dir = ensure_dirs(root, output_dir)
    active_profiles = [profile for profile in PROFILES if profile.name in set(args.profiles)]

    all_results: list[dict] = []
    all_processed: list[pd.DataFrame] = []

    for name in args.datasets:
        results, processed_frames = analyze_dataset(name, DATASETS[name], dataset_dir, active_profiles, args.models, args.n_splits)
        all_results.extend(results)
        all_processed.extend(processed_frames)

    results_df = pd.DataFrame(all_results).sort_values(["dataset", "profile", "eval_mode"]).reset_index(drop=True)
    processed_df = pd.concat(all_processed, ignore_index=True)

    results_path = output_dir / "profile_results.csv"
    processed_path = output_dir / "processed_rows.parquet"
    summary_path = output_dir / "summary.json"

    results_df.to_csv(results_path, index=False)
    processed_df.to_parquet(processed_path, index=False)
    build_analysis_tables(results_df, output_dir, args.models)
    build_profile_stage_ablation(results_df, output_dir)

    summary = {
        "datasets": list(args.datasets),
        "profiles": [profile.name for profile in active_profiles],
        "model_families": list(args.models),
        "n_splits_requested": int(args.n_splits),
        "evaluation_modes": sorted(results_df["eval_mode"].unique().tolist()),
        "results_path": str(results_path.relative_to(root)),
        "processed_path": str(processed_path.relative_to(root)),
        "profile_stage_ablation_path": str((output_dir / "profile_stage_ablation.csv").relative_to(root)),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    display_cols = [
        "dataset",
        "model_family",
        "profile",
        "eval_mode",
        "rows_valid",
        "unique_standardized_molecules",
        "rows_changed_by_profile",
        "duplicate_rows_removed",
        "cross_split_collision_groups",
        "cross_split_rows_dropped",
        "rows_dropped_for_label_conflict",
        "folds_used",
        "roc_auc",
        "average_precision",
        "rmse",
        "r2",
    ]
    print(results_df[[col for col in display_cols if col in results_df.columns]].to_string(index=False))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
