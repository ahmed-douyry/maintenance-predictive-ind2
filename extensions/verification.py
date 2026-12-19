"""Vérifier les groupes, les métriques et les prédictions de régression des checkpoints."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from .pronostic import Regression,load_domain,vibr_stats
from .analyse import group_rul,classification

def verify_extensions(root):
    root=Path(root)
    torch.set_num_threads(1)
    out=root/"outputs/resultats_rul_brut"
    p=pd.read_csv(out/"predictions.csv.gz")
    ann=pd.read_csv(out/"annotations.csv.gz")
    loaded=0
    mismatch = 0
    largest = 0.0
    for domain,group in p.groupby("domain"):
        meta,x=load_domain(root,domain)
        age=torch.tensor(meta.age_min.values,dtype=torch.float32)
        tab=vibr_stats(x,age)
        for (k,seed,f,method),g in group.groupby(["pli","graine","budget","methode"]):
            test=meta.reset_index().merge(g[["bearing","age_min"]],on=["bearing","age_min"],how="right",
                                          validate="one_to_one")["index"].to_numpy(copy=True)
            assert np.allclose(meta.iloc[test].rul_min,g.rul_min)
            folds=sorted(meta.bearing.unique())
            expected=np.flatnonzero(meta.bearing==folds[k]) if domain=="xjtu" else np.flatnonzero(meta.split=="Test_set")
            assert set(test)==set(expected)
            ids=ann[(ann.domain==domain)&(ann.pli==k)&(ann.graine==seed)&(ann.budget==f)].row
            assert not set(meta.iloc[ids].bearing)&set(g.bearing)
            stem=out/f"{domain}_{k}_{seed}_{int(f*100)}_{method}"
            if method=="mediane":
                represented=meta.iloc[ids].drop_duplicates("bearing")
                actual=np.median(represented.age_min+represented.rul_min)-age[test].numpy()
            elif method=="gb":
                actual=joblib.load(stem.with_suffix(".joblib")).predict(tab[test]);loaded+=1
            else:
                if method=="direct":stem=out/f"xjtu_0_{seed}_100_ssl_ajuste"
                checkpoint=torch.load(stem.with_suffix(".pt"),weights_only=True)
                age_scale=checkpoint.get("age_scale",100.0)
                target_scale=checkpoint.get("target_scale",100.0)
                model=Regression(age_scale=age_scale);model.load_state_dict(checkpoint["state"]);model.eval()
                with torch.no_grad():actual=model((x[test]-checkpoint["mean"])/checkpoint["scale"],age[test]).numpy()*target_scale
                loaded+=1
            values = np.maximum(0, actual)
            assert np.isfinite(values).all()
            mismatch += int((~np.isclose(values, g.prediction_min, rtol=2e-6, atol=3e-5)).sum())
            largest = max(largest, float(np.abs(values - g.prediction_min).max()))
    historical=pd.read_csv(root/"outputs/sorties_rul/predictions.csv.gz").assign(domain="xjtu_15")
    keys=["domain","methode","budget","graine"]
    scores=group_rul(pd.concat([historical,p]),keys).sort_values(keys)
    saved=pd.read_csv(root/"reference_metrics/rul_scores.csv").sort_values(keys)
    assert len(saved)==159 and scores[keys].reset_index(drop=True).equals(saved[keys].reset_index(drop=True))
    np.testing.assert_allclose(scores.drop(columns=keys),saved.drop(columns=keys),rtol=1e-10,atol=1e-12)
    mf=pd.read_csv(root/"outputs/resultats_mfpt/predictions.csv")
    m=pd.read_csv(root/"data/donnees_transfert/mfpt.csv")
    assert set(m[m.split=="test"].file).isdisjoint(m[m.split=="train"].file)
    for _,g in mf[mf.domain=="mfpt"].groupby(["method","seed","fraction"]):
        assert len(g)==280 and set(g.row)==set(m.index[m.split=="test"])
        assert np.array_equal(g.true,m.loc[g.row,"label"])
    mk=["domain","method","seed","fraction"]
    a=classification(mf,[0,1,3]).sort_values(mk)
    b=pd.read_csv(root/"reference_metrics/mfpt_scores.csv").sort_values(mk)
    assert len(a)==54 and a[mk].reset_index(drop=True).equals(b[mk].reset_index(drop=True))
    np.testing.assert_allclose(a.drop(columns=mk),b.drop(columns=mk),atol=1e-12)
    return dict(concordance=mismatch == 0, hors_tolerance=mismatch, ecart_max_min=largest,
                rtol=2e-6, atol_minutes=3e-5, rul_score_rows=len(saved),rul_checkpoint_evaluations=loaded,mfpt_score_rows=len(b),
                raw_rul_prediction_rows=len(p),diagnostic_prediction_rows=len(mf))
