"""Sensibilité CWRU avec acquisitions disjointes et les entraîneurs du notebook."""
import argparse
import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .analyse import classification


def partitions(meta):
    roles = meta.load.map({0: "train", 1: "validation", 2: "load_2", 3: "load_3"})
    if roles.isna().any() or not meta.window_id.is_unique:
        raise ValueError("Charge inconnue ou fenêtre dupliquée")
    if roles.groupby(meta.record_id).nunique().ne(1).any():
        raise ValueError("Une acquisition appartient à plusieurs partitions")
    for role in ["train", "validation", "load_2", "load_3"]:
        if set(meta.loc[roles == role, "label"]) != set(range(4)):
            raise ValueError(f"Classes incomplètes dans {role}")
    return meta.assign(split=roles)


def notebook_training(root):
    """Charger uniquement imports et définitions de la partie CWRU autonome."""
    notebook = json.loads((root / "notebooks/Maintenance_predictive_IND2_complet.ipynb").read_text())
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        tree.body = [node for node in tree.body if isinstance(node, (
            ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
        exec(compile(tree, "<notebook CWRU>", "exec"), scope)
        if "train_all" in scope:
            break
    scope["CLASS_NAMES"] = ["sain", "bague_interieure", "bille", "bague_exterieure"]
    return scope


def run(root, out):
    meta = partitions(pd.read_csv(root / "data/csv/metadonnees_fenetres.csv"))
    waves = pd.read_csv(root / "data/csv/signaux_fenetres.csv", float_precision="round_trip")
    x = np.ascontiguousarray(waves.set_index("window_id").loc[meta.window_id].to_numpy(np.float32))
    fns = notebook_training(root)
    cfg = json.loads((root / "outputs/sorties_experience/config_frozen.json").read_text())
    cfg.update(name="cwru_acquisitions", seeds=[17, 42, 2026, 71, 103], threads=1,
               source_loads=[0], validation_loads=[1], pretrain_epochs=10, supervised_epochs=20)
    out.mkdir(parents=True, exist_ok=False)
    meta.to_csv(out / "partitions.csv", index=False)
    fns["save_json"](out / "configuration.json", cfg)
    manifest = fns["train_all"](x, meta, cfg, out)
    frames = []
    for domain in ["load_2", "load_3"]:
        subset = meta[meta.split == domain]
        features, _ = fns["spectral_features"](x[subset.index])
        normalized = fns["normalize_windows"](x[subset.index])
        for item in manifest:
            checkpoint = out / item["model_file"]
            if item["method"] == "spectral_gb":
                pred = joblib.load(checkpoint).predict(features)
            else:
                model = fns["Classifier"]()
                model.load_state_dict(torch.load(checkpoint, weights_only=True))
                pred = fns["predict_proba"](model, normalized).argmax(axis=1)
            frames.append(subset[["window_id", "record_id"]].assign(
                domain=domain, true=subset.label, pred=pred,
                **{k: item[k] for k in ["method", "seed", "fraction"]}))
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    scores = classification(predictions, list(range(4)))
    scores.to_csv(out / "scores.csv", index=False)
    scores.drop(columns="seed").groupby(["domain","method","fraction"]).agg(
        ["mean","std"]).to_csv(out / "synthese.csv")
    budgets = pd.read_csv(out / "label_budgets.csv")
    joined = scores.merge(budgets, on=["seed","fraction"], validate="many_to_one")
    paired = joined.query("method == 'ssl_finetune'").merge(
        joined.query("method == 'cnn_scratch'"), on=["seed","domain"], suffixes=("_ssl","_cnn"))
    paired["gain_points"] = 100 * (paired.macro_f1_ssl - paired.macro_f1_cnn)
    paired["annotations_economisees"] = paired.total_labeled_cnn - paired.total_labeled_ssl
    paired.to_csv(out / "appariements.csv", index=False)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for ax, (domain, group) in zip(axes, joined.groupby("domain")):
        for method, rows in group.groupby("method"):
            summary = rows.groupby("total_labeled").macro_f1.agg(["mean", "std"])
            ax.errorbar(summary.index, summary["mean"], yerr=summary["std"],
                        marker="o", capsize=3, label=method)
        ax.set(xscale="log", xlabel="Fenêtres annotées (train + validation)", title=domain[-1]+" HP")
    axes[0].set_ylabel("Macro-F1 (moyenne ± écart-type)")
    axes[1].legend(fontsize=8)
    fig.savefig(out / "performance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie", type=Path)
    run(Path(__file__).resolve().parents[1], parser.parse_args().sortie)
