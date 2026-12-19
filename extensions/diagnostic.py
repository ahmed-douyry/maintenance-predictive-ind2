"""Diagnostic CWRU → MFPT. Évaluation sur des acquisitions entières réservées."""
from copy import deepcopy
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support,accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from scipy.signal import hilbert
from scipy.stats import kurtosis,skew
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, 31, stride=4, padding=15), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv1d(16, 32, 15, stride=4, padding=7), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv1d(32, 64, 7, stride=2, padding=3), nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(self, x):
        return self.layers(x)


def spectral_features(windows, sample_rate=12000):
    x = np.asarray(windows, dtype=np.float64)
    eps = 1e-12
    rms = np.sqrt(np.mean(x*x, axis=1))
    peak = np.max(np.abs(x), axis=1)
    stats = [rms, x.std(axis=1), peak, np.ptp(x, axis=1), np.mean(np.abs(x), axis=1),
             peak / (rms + eps), skew(x, axis=1), kurtosis(x, axis=1, fisher=False)]
    features = list(stats)
    names = ["rms", "std", "peak", "peak_to_peak", "mean_abs", "crest", "skew", "kurtosis"]
    centered = x - x.mean(axis=1, keepdims=True)
    for prefix, signal in [("fft", centered), ("envelope", np.abs(hilbert(centered, axis=1)))]:
        p = np.abs(np.fft.rfft(signal * np.hanning(x.shape[1]), axis=1)) ** 2
        p[:, 0] = 0
        p /= (p.sum(axis=1, keepdims=True) + eps)
        f = np.fft.rfftfreq(x.shape[1], 1 / sample_rate)
        centroid = (p * f).sum(axis=1)
        spread = np.sqrt((p * (f[None, :] - centroid[:, None])**2).sum(axis=1))
        features += [centroid, spread, -(p * np.log(p + eps)).sum(axis=1), f[p.argmax(axis=1)]]
        names += [f"{prefix}_{name}" for name in ["centroid", "spread", "entropy", "dominant_hz"]]
        # 12 non-overlapping physical bands from 0 to Nyquist.
        for band in range(12):
            mask = (f >= band * 500) & (f < (band + 1) * 500 + (1e-9 if band == 11 else 0))
            features.append(p[:, mask].sum(axis=1))
            names.append(f"{prefix}_band_{band:02d}")
    return np.nan_to_num(np.column_stack(features)).astype(np.float32), names

def normalized(x):
    return torch.tensor(((x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)).astype("float32"))[:,None]

def fit_cnn(net,x,y,ids,seed,steps):
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
    weights=len(ids)/(3*torch.bincount(y[ids],minlength=3).float().clamp_min(1.0))
    for _ in range(steps):
        j=ids[torch.randperm(len(ids))[:32].numpy()]
        loss=nn.functional.cross_entropy(net(x[j]),y[j],weight=weights)
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()

def experiment_mfpt(root,out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    meta=pd.read_csv(root/"data/csv/metadonnees_fenetres.csv")
    features=pd.read_csv(root/"data/csv/caracteristiques_spectrales.csv").set_index("window_id").loc[meta.window_id].to_numpy()
    raw=pd.read_csv(root/"data/csv/signaux_fenetres.csv").set_index("window_id").loc[meta.window_id].to_numpy(np.float32)
    target=pd.read_csv(root/"data/donnees_transfert/mfpt.csv")
    tx=np.load(root/"data/donnees_transfert/mfpt.npz")["x"]
    tf,_=spectral_features(tx)
    labels=np.array([0,1,3])
    src=np.flatnonzero((meta.split=="train") & meta.label.isin(labels))
    ref=np.flatnonzero((meta.load==2) & meta.label.isin(labels))
    test=np.flatnonzero(target.split=="test")
    assert not set(meta.record_id[src]) & set(meta.record_id[ref])
    assert not set(target.file[test]) & set(target[target.split=="train"].file)
    sx,tx=normalized(raw),normalized(tx)
    sy=torch.tensor(np.searchsorted(labels,meta.label))
    ty=torch.tensor(np.searchsorted(labels,target.label))
    preds=[];selections=[]
    for seed in (17,42,2026):
        rng=np.random.default_rng(seed)
        orders=[rng.permutation(np.flatnonzero((target.split=="train")&(target.label==c))) for c in labels]
        for method in ["gb","scratch","ssl"]:
            if method=="gb":
                y_src=sy[src].numpy()
                base=GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=seed).fit(
                    features[src],y_src,sample_weight=compute_sample_weight("balanced",y_src))
            else:
                torch.manual_seed(seed)
                base=nn.Sequential(Encoder(),nn.Linear(64,3))
                if method=="ssl":
                    base[0].load_state_dict(torch.load(root/f"outputs/sorties_experience/models/encoder_aug_s{seed}.pt",weights_only=True))
                base=fit_cnn(base,sx,sy,src,seed,120)
            for fraction in (0.,.01,.05,.2,1.):
                model=base
                if fraction:
                    ids=np.concatenate([a[:int(np.ceil(len(a)*fraction))] for a in orders])
                    if method=="gb":
                        selections.extend((seed,fraction,int(i),target.file[i]) for i in ids)
                        y_comb=np.concatenate([sy[src].numpy(),ty[ids].numpy()])
                        model=GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=seed).fit(
                            np.concatenate([features[src],tf[ids]]),y_comb,
                            sample_weight=compute_sample_weight("balanced",y_comb))
                    else:model=fit_cnn(deepcopy(base),tx,ty,ids,seed,40)
                stem=out/f"{method}_{seed}_{int(fraction*100)}"
                if method=="gb":joblib.dump(model,stem.with_suffix(".joblib"),compress=3)
                else:torch.save(model.state_dict(),stem.with_suffix(".pt"))
                for domain,ind,w,f,y,files in [("mfpt",test,tx,tf,ty,target.file),
                                              ("cwru_2hp",ref,sx,features,sy,meta.record_id)]:
                    if fraction and domain=="cwru_2hp":continue
                    with torch.no_grad():
                        pred=model.predict(f[ind]) if method=="gb" else model(w[ind]).argmax(1).numpy()
                    preds.append(pd.DataFrame(dict(domain=domain,method=method,seed=seed,fraction=fraction,
                               row=ind,file=files.iloc[ind].values,true=labels[y[ind].numpy()],pred=labels[pred])))
    pd.concat(preds).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(selections,columns=["seed","fraction","row","file"]).to_csv(out/"annotations.csv",index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie", type=Path, help="Nouveau dossier de résultats")
    experiment_mfpt(Path(__file__).resolve().parents[1], parser.parse_args().sortie)
