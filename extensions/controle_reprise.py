"""Contrôler les identifiants, les prédictions et les budgets des deux nouvelles études."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .acquisitions import partitions
from .analyse import classification, group_rul


def same_scores(actual, expected, keys):
    left = actual.set_index(keys).sort_index()
    right = expected.set_index(keys).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left[right.columns], right, rtol=1e-10, atol=1e-10)


def verify(root):
    root = Path(root)
    cw = root / "outputs/resultats_cwru_acquisitions"
    meta = partitions(pd.read_csv(root / "data/csv/metadonnees_fenetres.csv")).set_index("window_id")
    cfg = json.loads((cw / "configuration.json").read_text())
    selections = json.loads((cw / "label_selections.json").read_text())
    budgets = pd.read_csv(cw / "label_budgets.csv").set_index(["seed","fraction"])
    assert len(selections) == len(budgets) == 20
    previous = {}
    for s in sorted(selections, key=lambda item: item["fraction"]):
        counts = budgets.loc[s["seed"],s["fraction"]]
        for role in ["train","validation"]:
            ids = s[f"{role}_window_ids"]
            assert len(ids) == len(set(ids)) == counts[f"{role}_labeled"]
            assert meta.loc[ids,"split"].eq(role).all()
            assert previous.get((s["seed"],role),set()) <= set(ids)
            previous[s["seed"],role] = set(ids)
    p = pd.read_csv(cw / "predictions.csv.gz")
    ck = ["domain","method","seed","fraction"]
    assert set(p.method) == set(cfg["methods"]) and set(p.seed) == set(cfg["seeds"])
    assert p.groupby(ck).ngroups == 200
    for (domain, _, _, _), g in p.groupby(ck):
        assert g.window_id.is_unique and set(g.window_id) == set(meta.index[meta.split == domain])
        np.testing.assert_array_equal(meta.loc[g.window_id,"label"],g.true)
    same_scores(classification(p,range(4)),pd.read_csv(cw / "scores.csv"),ck)

    out = root / "outputs/resultats_xjtu_complets"
    meta = pd.read_csv(root / "data/donnees_xjtu_completes/acquisitions.csv")
    assert meta.groupby("bearing").pli.nunique().eq(1).all()
    assert meta.groupby("pli").bearing.nunique().eq(3).all()
    ends = meta.groupby("bearing").age_min.transform("max")
    np.testing.assert_array_equal(ends-meta.age_min, meta.rul_min)
    marks = pd.read_csv(out / "annotations.csv.gz")
    assert marks.groupby(["pli","graine","budget"]).ngroups == 60
    for (fold,seed),g in marks.groupby(["pli","graine"]):
        tr = np.flatnonzero(~meta.pli.isin([fold,fold%5+1]))
        order = np.random.default_rng(seed).permutation(tr)
        for budget,rows in g.groupby("budget"):
            np.testing.assert_array_equal(rows.row,order[:int(np.ceil(len(tr)*budget))])
            np.testing.assert_array_equal(meta.loc[rows.row,"bearing"],rows.bearing)
    r = pd.read_csv(out / "predictions.csv.gz")
    truth = meta.set_index(["bearing","age_min"]).sort_index()
    keys = ["methode","budget","graine"]
    assert r.groupby(keys).ngroups == 60
    for _,g in r.groupby(keys):
        observed = g.set_index(["bearing","age_min"]).sort_index()
        pd.testing.assert_index_equal(truth.index,observed.index)
        np.testing.assert_array_equal(observed[["pli","rul_min"]],truth[["pli","rul_min"]])
    same_scores(group_rul(r,keys),pd.read_csv(out/"scores.csv"),keys)
    same_scores(group_rul(r,keys+["bearing"]),pd.read_csv(out/"scores_par_roulement.csv"),keys+["bearing"])
    return dict(fenetres_cwru=p.window_id.nunique(),
                predictions_cwru=len(p),scores_cwru=200,acquisitions_xjtu=len(meta),
                roulements_xjtu=meta.bearing.nunique(),predictions_rul=len(r),scores_rul=60)


def verify_rul_checkpoints(root, par_roulement=False):
    """Rejouer le prétraitement et l'inférence des modèles du pronostic complet."""
    import joblib
    import torch
    from .pronostic import Regression, vibr_stats

    root = Path(root)
    dataset = root/"data/donnees_xjtu_completes"
    out = root/"outputs"/("resultats_xjtu_trajectoires" if par_roulement else "resultats_xjtu_complets")
    meta = pd.read_csv(dataset/"acquisitions.csv")
    x = torch.from_numpy(np.load(dataset/"signaux.npz")["x"])
    age = torch.tensor(meta.age_min.values,dtype=torch.float32)
    features = vibr_stats(x,age)
    marks = pd.read_csv(out/"annotations.csv.gz").groupby(["pli","graine","budget"])
    frame = pd.read_csv(out/"predictions.csv.gz")
    torch.set_num_threads(1)
    loaded = 0
    mismatch = 0
    largest = 0.0
    for fold, data in frame.groupby("pli"):
        tr = np.flatnonzero(~meta.pli.isin([fold,fold%5+1]))
        test = np.flatnonzero(meta.pli==fold)
        center = x[tr].mean((0,2),keepdim=True)
        scale = x[tr].std((0,2),keepdim=True).clamp_min(1e-8)
        z = (x[test]-center)/scale
        indices = pd.MultiIndex.from_frame(meta.iloc[test][["bearing","age_min"]])
        for (method,seed,budget),g in data.groupby(["methode","graine","budget"]):
            suffix = f"{budget}roulements" if par_roulement else str(int(budget*100))
            base = out/"models"/f"{method}_{fold}_{seed}_{suffix}"
            if method == "mediane":
                ids = marks.get_group((fold,seed,budget)).row
                obs = meta.iloc[ids].drop_duplicates("bearing")
                prediction = np.median(obs.age_min+obs.rul_min)-age[test].numpy()
            elif method == "gb":
                prediction = joblib.load(base.with_suffix(".joblib")).predict(features[test])
                loaded += 1
            else:
                ck = torch.load(base.with_suffix(".pt"),weights_only=True)
                torch.testing.assert_close(ck["mean"],center)
                torch.testing.assert_close(ck["scale"],scale)
                age_scale = ck.get("age_scale", 100.0)
                target_scale = ck.get("target_scale", 100.0)
                model = Regression(age_scale=age_scale)
                model.load_state_dict(ck["state"])
                model.eval()
                with torch.no_grad():
                    prediction = model(z,age[test]).numpy()*target_scale
                loaded += 1
            saved = g.set_index(["bearing","age_min"]).loc[indices,"prediction_min"]
            values = np.maximum(prediction, 0)
            assert np.isfinite(values).all()
            mismatch += int((~np.isclose(values, saved, rtol=1e-6, atol=1e-5)).sum())
            largest = max(largest, float(np.abs(values - saved).max()))
    return {"concordance": mismatch == 0, "hors_tolerance": mismatch, "ecart_max_min": largest,
            "rtol": 1e-6, "atol_minutes": 1e-5, "checkpoints_recharges":loaded,"predictions_verifiees":len(frame)}
