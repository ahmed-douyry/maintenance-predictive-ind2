"""Ajouter le contrôle supervisé entraîné exclusivement sur les annotations MFPT."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from .analyse import classification
from .diagnostic import Encoder, experiment_mfpt, fit_cnn, normalized


def cible(root, source_run, out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    target = pd.read_csv(root/"data/donnees_transfert/mfpt.csv")
    classes = np.array([0,1,3])
    x = normalized(np.load(root/"data/donnees_transfert/mfpt.npz")["x"])
    y = torch.tensor(np.searchsorted(classes,target.label))
    marks = pd.read_csv(source_run/"annotations.csv")
    test = np.flatnonzero(target.split=="test")
    predictions = []
    for (seed, fraction), g in marks.groupby(["seed","fraction"]):
        ids = g.row.to_numpy()
        if not target.iloc[ids].split.eq("train").all():
            raise ValueError("Acquisition de test dans les annotations")
        torch.manual_seed(seed)
        model = nn.Sequential(Encoder(),nn.Linear(64,3))
        model = fit_cnn(model,x,y,ids,seed,40)
        torch.save(model.state_dict(),out/f"scratch_cible_{seed}_{int(fraction*100)}.pt")
        with torch.no_grad():
            pred = classes[model(x[test]).argmax(1).numpy()]
        predictions.append(target.iloc[test][["file"]].assign(row=test,domain="mfpt",seed=seed,
            method="scratch_cible",fraction=fraction,true=target.label.iloc[test],pred=pred))
    combined = pd.concat([pd.read_csv(source_run/"predictions.csv"),*predictions],ignore_index=True)
    combined.to_csv(out/"predictions.csv.gz",index=False)
    classification(combined,classes).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie",type=Path)
    out=parser.parse_args().sortie
    root=Path(__file__).resolve().parents[1]
    experiment_mfpt(root,out/"source")
    cible(root,out/"source",out/"comparaison")
