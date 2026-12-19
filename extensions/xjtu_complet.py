"""Étude RUL brute, cinq plis stratifiés par régime sur les 15 roulements XJTU-SY."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor

from .analyse import group_rul
from .pronostic import BUDGETS, SEEDS, contrastive, train_reg, vibr_stats

ROOT = Path(__file__).resolve().parents[1]


def prepare(archive, output):
    """Conserver une fenêtre synchrone par acquisition et vérifier la couverture."""
    expected = pd.read_csv(ROOT / "data/csv/xjtu_sy_vibrations.csv").groupby("bearing").size()
    rows, windows = [], []
    for bearing, count in expected.items():
        folders = list(archive.rglob(bearing))
        if len(folders) != 1:
            raise ValueError(f"Dossier ambigu ou absent pour {bearing}")
        folder = folders[0]
        files = sorted(folder.glob("*.csv"), key=lambda p: int(p.stem))
        if [int(p.stem) for p in files] != list(range(1, count + 1)):
            raise ValueError(f"Trajectoire incomplète pour {bearing}")
        regime, fold = map(int, bearing.removeprefix("Bearing").split("_"))
        for age, path in enumerate(files):
            raw = path.read_bytes()
            stream = BytesIO(raw)
            if stream.readline().strip() != b"Horizontal_vibration_signals,Vertical_vibration_signals":
                raise ValueError(f"Voies inattendues dans {path}")
            window = np.loadtxt(stream,delimiter=",",max_rows=1024,dtype=np.float32)
            if window.shape != (1024,2):
                raise ValueError(f"Fenêtre incomplète dans {path}")
            windows.append(window.T)
            rows.append((bearing,regime,fold,age,count-1-age,str(path.relative_to(archive)),
                         sha256(raw).hexdigest()))
    x = np.stack(windows)
    if not np.isfinite(x).all():
        raise ValueError("Échantillon vibratoire invalide")
    meta = pd.DataFrame(rows,columns=["bearing","regime","pli","age_min","rul_min","file","sha256"])
    pilot = pd.read_csv(ROOT / "data/donnees_transfert/xjtu.csv")
    key = ["bearing","age_min","rul_min","sha256"]
    pd.testing.assert_frame_equal(meta.loc[meta.regime == 1, key].reset_index(drop=True),pilot[key])
    np.testing.assert_array_equal(x[meta.regime == 1], np.load(ROOT / "data/donnees_transfert/xjtu.npz")["x"])
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output / "signaux.npz", x=x)
    meta.to_csv(output / "acquisitions.csv",index=False)



def figures_completes(scores, predictions, out, par_roulement=False):
    import matplotlib.pyplot as plt

    labels = {"gb":"Gradient boosting", "mediane":"Médiane", "scratch":"CNN de zéro",
              "ssl_gele":"SSL gelé", "ssl_ajuste":"SSL ajusté"}
    fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for method, g in scores.groupby("methode"):
        for ax,metric in zip(axes,["RMSE","log10_NASA"]):
            points = g.groupby("budget")[metric].agg(["mean","std"])
            ax.errorbar(points.index * (1 if par_roulement else 100), points["mean"], yerr=points["std"],
                        marker="o", capsize=3, label=labels[method])
            ticks = [1,3,6,9] if par_roulement else [1,5,20,100]
            ax.set(xscale="linear" if par_roulement else "log", xticks=ticks,
                   xticklabels=ticks, xlabel="Roulements annotés" if par_roulement else "Acquisitions annotées (%)")
    axes[0].set_ylabel("RMSE (min)")
    axes[1].set_ylabel("log₁₀ du score NASA total")
    axes[0].legend(fontsize=8)
    fig.suptitle("15 roulements XJTU-SY · moyenne et écart-type sur trois graines")
    fig.savefig(out/"performance.png",dpi=180)
    plt.close(fig)

    selected = 3 if par_roulement else 0.05
    sample = predictions.query("graine == 17 and budget == @selected and methode == 'ssl_ajuste'")
    fig, axes = plt.subplots(3,5,figsize=(13,7),constrained_layout=True)
    for ax,(bearing,g) in zip(axes.flat,sample.groupby("bearing")):
        ax.plot(g.age_min,g.rul_min,label="Observée",color="#273746")
        ax.plot(g.age_min,g.prediction_min,label="Prédite",alpha=.8,color="#c35b26",lw=.9)
        ax.set_title(bearing,fontsize=10)
    axes[0,0].legend(fontsize=7)
    fig.supxlabel("Âge depuis le début de la trajectoire (min)")
    fig.supylabel("RUL (min), échelles propres à chaque roulement")
    unit = "3 roulements annotés" if par_roulement else "5 % des acquisitions annotées"
    fig.suptitle(f"SSL ajusté · {unit} · graine 17")
    fig.savefig(out/"trajectoires.png",dpi=180)
    plt.close(fig)

def budgets_roulements(meta, train, seed):
    """Tirages imbriqués équilibrés par régime, à partir des identités de train."""
    rng = np.random.default_rng(seed)
    pool = meta.iloc[train]
    regimes = rng.permutation(sorted(pool.regime.unique()))
    columns = [rng.permutation(sorted(pool.loc[pool.regime == r, "bearing"].unique()))
               for r in regimes]
    order = np.stack(columns, axis=1).ravel()
    if len(order) != 9 or len(regimes) != 3 or len(set(order)) != 9:
        raise ValueError("Neuf roulements de train répartis sur trois régimes sont attendus")
    for count in (1, 3, 6, 9):
        yield count, train[pool.bearing.isin(order[:count]).to_numpy()]


def experience(data, out, par_roulement=False):
    meta = pd.read_csv(data / "acquisitions.csv")
    x = torch.from_numpy(np.load(data / "signaux.npz")["x"])
    if x.shape != (len(meta),2,1024) or meta.bearing.nunique() != 15:
        raise ValueError("Format XJTU-SY complet attendu")
    out.mkdir(parents=True, exist_ok=False)
    models = out / "models"
    models.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    age = torch.tensor(meta.age_min.values,dtype=torch.float32)
    y = torch.tensor(meta.rul_min.values,dtype=torch.float32)
    features = vibr_stats(x,age)
    predictions, annotations, histories = [], [], []
    for fold in range(1,6):
        val = fold % 5 + 1
        tr = np.flatnonzero(~meta.pli.isin([fold,val]))
        va = np.flatnonzero(meta.pli == val)
        te = np.flatnonzero(meta.pli == fold)
        center = x[tr].mean((0,2),keepdim=True)
        scale = x[tr].std((0,2),keepdim=True).clamp_min(1e-8)
        z = (x-center)/scale
        age_scale = max(float(age[tr].max()), 1.0)
        target_scale = max(float(y[tr].max()), 1.0)
        val_data = (z[va], age[va], y[va])
        for seed in SEEDS:
            encoder, losses = contrastive(z[tr],seed)
            histories.extend((fold, seed, i, loss) for i, loss in enumerate(losses))
            torch.save(dict(state=encoder.state_dict(),mean=center,scale=scale),
                       models / f"encodeur_{fold}_{seed}.pt")
            order = np.random.default_rng(seed).permutation(tr)
            selections = (budgets_roulements(meta, tr, seed) if par_roulement else
                          ((f, order[:int(np.ceil(f * len(order)))]) for f in BUDGETS))
            for fraction, ids in selections:
                annotations.extend((fold,seed,fraction,i,meta.bearing[i]) for i in ids)
                suffix = f"{fraction}roulements" if par_roulement else str(int(fraction * 100))
                stem = f"{fold}_{seed}_{suffix}"
                unique = meta.iloc[ids].drop_duplicates("bearing")
                median = float(np.median(unique.age_min+unique.rul_min))
                gb = GradientBoostingRegressor(n_estimators=60,max_depth=2,random_state=seed)
                gb.fit(features[ids],y[ids])
                joblib.dump(gb,models / f"gb_{stem}.joblib",compress=3)
                estimates = {"mediane": median-age[te].numpy(), "gb": gb.predict(features[te])}
                for method in ["scratch","ssl_gele","ssl_ajuste"]:
                    model = train_reg(z,age,y,ids,seed,encoder if method != "scratch" else None,
                                      frozen=method == "ssl_gele",
                                      age_scale=age_scale,target_scale=target_scale,val_data=val_data)
                    torch.save(dict(state=model.state_dict(),mean=center,scale=scale,
                                    age_scale=age_scale,target_scale=target_scale),
                               models / f"{method}_{stem}.pt")
                    with torch.no_grad():
                        estimates[method] = model(z[te],age[te]).numpy()*target_scale
                for method, pred in estimates.items():
                    predictions.append(meta.iloc[te][["bearing","age_min","rul_min","pli"]].assign(
                        methode=method,graine=seed,budget=fraction,prediction_min=np.maximum(0,pred)))
            print(f"Pli {fold}, graine {seed} terminé",flush=True)
    pred = pd.concat(predictions,ignore_index=True)
    keys = ["methode","budget","graine"]
    pred.to_csv(out / "predictions.csv.gz",index=False)
    scores = group_rul(pred,keys)
    scores.to_csv(out / "scores.csv",index=False)
    group_rul(pred,keys+["bearing"]).to_csv(out / "scores_par_roulement.csv",index=False)
    scores.groupby(keys[:2])[["RMSE","MAE","R2","NASA","NASA_moyen","log10_NASA"]].agg(
        ["mean","std"]).to_csv(out / "synthese.csv")
    figures_completes(scores,pred,out,par_roulement)
    marks = pd.DataFrame(annotations,columns=["pli","graine","budget","row","bearing"])
    marks.to_csv(out / "annotations.csv.gz",index=False)
    marks.groupby(["pli","graine","budget"]).agg(acquisitions=("row","size"),
        roulements=("bearing","nunique")).to_csv(out / "budgets.csv")
    pd.DataFrame(histories,columns=["pli","graine","step","loss"]).to_csv(out / "convergence.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preparer","entrainer","trajectoires"])
    parser.add_argument("entree",type=Path)
    parser.add_argument("sortie",type=Path)
    args = parser.parse_args()
    if args.action == "preparer":
        prepare(args.entree, args.sortie)
    else:
        experience(args.entree, args.sortie, par_roulement=args.action == "trajectoires")
