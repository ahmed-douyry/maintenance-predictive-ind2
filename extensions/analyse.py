"""Recalculer les tableaux scientifiques à partir des prédictions individuelles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import r2_score,accuracy_score,precision_recall_fscore_support

def rul_metrics(truth,pred):
    truth=np.asarray(truth,dtype=float)
    pred=np.asarray(pred,dtype=float)
    if truth.ndim != 1 or not truth.size or truth.shape!=pred.shape or not np.isfinite([truth,pred]).all():
        raise ValueError("Paires de RUL finies et alignées attendues")
    err=pred-truth
    a=np.where(err<0,-err/13,err/10)
    positive=a[a>0]
    log_total=logsumexp(positive+np.log(-np.expm1(-positive))) if len(positive) else -np.inf
    with np.errstate(over="ignore"):
        total=np.exp(log_total)
        mean=np.exp(log_total-np.log(len(err)))
    return dict(n=len(err),RMSE=np.sqrt(np.mean(err**2)),MAE=np.abs(err).mean(),
                R2=r2_score(truth,pred) if len(np.unique(truth))>1 else np.nan,
                NASA=total,NASA_moyen=mean,log10_NASA=log_total/np.log(10),
                max_surestimation=err.max(),max_sous_estimation=-err.min())

def group_rul(frame,keys):
    return pd.DataFrame([{**dict(zip(keys,idx)),**rul_metrics(g.rul_min,g.prediction_min)}
                         for idx,g in frame.groupby(keys)])

def classification(frame,labels):
    keys=["domain","method","seed","fraction"]
    rows=[]
    for idx,g in frame.groupby(keys):
        p,r,f,n=precision_recall_fscore_support(g.true,g.pred,labels=labels,zero_division=0)
        row=dict(zip(keys,idx),accuracy=accuracy_score(g.true,g.pred),macro_f1=f.mean(),
                 macro_precision=p.mean(),macro_recall=r.mean())
        for i,c in enumerate(labels):
            row.update({f"precision_{c}":p[i],f"recall_{c}":r[i],f"f1_{c}":f[i]})
        rows.append(row)
    return pd.DataFrame(rows)

def analyse(root,out):
    out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(root/"outputs/resultats_rul_brut/predictions.csv.gz")
    hist=pd.read_csv(root/"outputs/sorties_rul/predictions.csv.gz").assign(domain="xjtu_15")
    keys=["domain","methode","budget","graine"]
    allpred=pd.concat([raw,hist],ignore_index=True)
    assert not allpred.duplicated(keys+["bearing","age_min"]).any()
    for _,g in allpred.groupby("domain"):
        expected=set(zip(g.bearing,g.age_min))
        for _,v in g.groupby(keys[1:]):
            assert set(zip(v.bearing,v.age_min))==expected
    scores=group_rul(allpred,keys)
    audit=scores[scores.domain=="xjtu_15"].merge(pd.read_csv(root/"outputs/sorties_rul/scores.csv"),
                on=keys[1:],validate="one_to_one",suffixes=("","_old"))
    assert len(audit)==24 and np.allclose(audit.NASA,audit.NASA_old,rtol=1e-12,atol=0)
    assert np.allclose(audit.RMSE,audit.RMSE_min)
    scores.to_csv(out/"rul_scores.csv",index=False)
    group_rul(allpred,keys+["bearing"]).to_csv(out/"rul_par_roulement.csv",index=False)
    scores.groupby(keys[:3])[["RMSE","NASA","MAE","R2","NASA_moyen","log10_NASA"]].agg(["mean","std"]).to_csv(out/"rul_synthese.csv")
    diag=pd.read_csv(root/"outputs/sorties_experience/predictions.csv")
    mfpt=pd.read_csv(root/"outputs/resultats_mfpt/predictions.csv")
    cw=classification(diag,[0,1,2,3])
    cw.to_csv(out/"cwru_scores.csv",index=False)
    cw.drop(columns="seed").groupby(["domain","method","fraction"]).agg(["mean","std"]).to_csv(out/"cwru_synthese.csv")
    mf=classification(mfpt,[0,1,3])
    mf.to_csv(out/"mfpt_scores.csv",index=False)
    piv=mf[mf.fraction==0].pivot(index=["method","seed"],columns="domain",values="macro_f1")
    piv.assign(ecart=piv.cwru_2hp-piv.mfpt).to_csv(out/"ecart_inter_machine.csv")
    budgets=pd.read_csv(root/"outputs/sorties_experience/label_budgets.csv")[["seed","fraction","total_labeled"]]
    window_meta=pd.read_csv(root/"data/csv/metadonnees_fenetres.csv").set_index("window_id")
    counts=[]
    for selected in json.loads((root/"outputs/sorties_experience/label_selections.json").read_text()):
        train=window_meta.loc[selected["train_window_ids"],"record_id"]
        val=window_meta.loc[selected["validation_window_ids"],"record_id"]
        counts.append(dict(graine=selected["seed"],budget=selected["fraction"],fenetres=len(train)+len(val),
            acquisitions_train=train.nunique(),acquisitions_validation=val.nunique(),
            acquisitions_distinctes=len(set(train)|set(val))))
    pd.DataFrame(counts).to_csv(out/"cout_acquisitions_cwru.csv",index=False)
    a=cw.merge(budgets,on=["seed","fraction"])
    paired=a[a.method=="ssl_finetune"].merge(a[a.method=="cnn_scratch"],on=["seed","domain"],suffixes=("_ssl","_cnn"))
    paired["gain"]=paired.macro_f1_ssl-paired.macro_f1_cnn
    paired["annotations_en_moins"]=paired.total_labeled_cnn-paired.total_labeled_ssl
    paired.to_csv(out/"budgets_apparies.csv",index=False)
    paired.groupby(["domain","fraction_ssl","fraction_cnn"]).agg(
        gain_moyen=("gain","mean"),ecart_type=("gain","std"),graines_gain_positif=("gain",lambda v:(v>0).sum()),
        annotations_en_moins=("annotations_en_moins","first")).to_csv(out/"efficacite_appariee.csv")
    mf.drop(columns="seed").groupby(["domain","method","fraction"]).agg(["mean","std"]).to_csv(out/"mfpt_synthese.csv")
    marks=pd.read_csv(root/"outputs/resultats_rul_brut/annotations.csv.gz")
    marks.groupby(["domain","pli","graine","budget"]).agg(acquisitions=("row","size"),
        roulements_annotes=("bearing","nunique")).to_csv(out/"budgets_rul.csv")
    return scores,mf
if __name__=="__main__":
    _root=Path(__file__).resolve().parents[1]
    analyse(_root,_root/"reports/analyse_scientifique")
