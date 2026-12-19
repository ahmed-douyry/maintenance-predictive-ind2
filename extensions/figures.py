"""Figures calculées depuis les sorties de chaque expérience."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch

def figures(root,out):
    d=pd.read_csv(out/"rul_scores.csv")
    r=pd.read_csv(root/"outputs/resultats_rul_brut/predictions.csv.gz")
    m=pd.read_csv(out/"mfpt_scores.csv")
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(out/f"{name}.png",dpi=165,bbox_inches="tight")
        plt.close(fig)
    cw=pd.read_csv(out/"cwru_scores.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    cw[(cw.domain=="load_3")&(cw.fraction==.05)].groupby("method")[
        ["f1_0","f1_1","f1_2","f1_3"]].mean().T.rename(
        index=dict(f1_0="sain",f1_1="int.",f1_2="bille",f1_3="ext.")).plot.bar(ax=axes[0])
    axes[0].set(ylabel="F1 moyen",title="CWRU à 3 HP · budget de 5 %",ylim=(0,1.05))
    axes[0].tick_params(axis="x",rotation=0)
    axes[0].legend(fontsize=7)
    err=r[(r.domain=="xjtu")&(r.graine==17)&(r.budget==.05)]
    edges=np.histogram_bin_edges(err.prediction_min-err.rul_min,bins=35)
    for name in ["scratch","ssl_ajuste","ssl_gele"]:
        g=err[err.methode==name]
        axes[1].hist(g.prediction_min-g.rul_min,bins=edges,label=name,histtype="step")
    axes[1].set(xlabel="RUL prédite moins réelle (min)",ylabel="Acquisitions",title="Erreurs sur les cinq roulements · graine 17")
    axes[1].legend(fontsize=8)
    finish(fig,"f1_et_erreurs")
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for (domain,axrow) in zip(["xjtu","femto"],axes):
        sub=d[(d.domain==domain)&(d.budget>0)]
        for method,g in sub.groupby("methode"):
            for ax,metric in zip(axrow,["RMSE","log10_NASA"]):
                t=g.groupby("budget")[metric].agg(["mean","std"])
                ax.errorbar(t.index*100,t["mean"],yerr=t["std"],label=method,marker=".",capsize=2)
                ax.set(xscale="log",xlabel="Acquisitions annotées (%)",ylabel=metric+" (min)" if metric=="RMSE" else "log₁₀ du score NASA",
                       title=domain.upper())
    axes[0,0].legend(fontsize=8)
    finish(fig,"pronostic_budgets")
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    selected=r[(r.domain=="xjtu")&(r.methode=="ssl_ajuste")&(r.graine==17)&(r.budget==.05)]
    vib=pd.read_csv(root/"data/csv/xjtu_sy_vibrations.csv")
    for ax,(bearing,g) in zip(axes.flat,selected.groupby("bearing")):
        ax.plot(g.age_min,g.rul_min,label="RUL réelle")
        ax.plot(g.age_min,g.prediction_min,label="SSL ajusté")
        ax.set(title=bearing,xlabel="Âge (min)",ylabel="RUL (min)")
    axes[0,0].legend(fontsize=8);axes.flat[-1].axis("off")
    finish(fig,"trajectoires_5pct_s17")
    fig,ax=plt.subplots(figsize=(8,4))
    for bearing,g in vib[vib.condition==1].groupby("bearing"):
        ax.plot(g.file_idx-1,g.rms_h,label=bearing,alpha=.85)
    ax.legend();ax.set(xlabel="Âge (min)",ylabel="RMS horizontale (g)",title="Dégradation des cinq roulements à 35 Hz")
    finish(fig,"degradation")
    fig,ax=plt.subplots(figsize=(8,4))
    for method,g in m.groupby("method"):
        s=g.groupby(["domain","fraction"]).macro_f1.mean()
        points=[s["cwru_2hp",0],*[s["mfpt",f] for f in [0,.01,.05,.2,1]]]
        ax.plot(range(6),points,"o-",label=method)
    ax.set_xticks(range(6),["CWRU 2 HP","MFPT direct","1 %","5 %","20 %","100 %"])
    ax.set(ylabel="Macro-F1 (3 classes)",ylim=(0,1.03));ax.legend()
    finish(fig,"transfert_mfpt")
    fig,ax=plt.subplots(figsize=(8,3))
    history=pd.read_csv(root/"outputs/resultats_rul_brut/convergence.csv")
    for seed,g in history[history.pli==0].groupby("graine"):ax.plot(g.step,g.loss,label=str(seed),alpha=.7)
    ax.set(xlabel="Pas d’optimisation",ylabel="NT-Xent",title="Pré-entraînement du premier pli XJTU-SY");ax.legend()
    finish(fig,"convergence_ssl")
    from sklearn.metrics import ConfusionMatrixDisplay
    mp=pd.read_csv(root/"outputs/resultats_mfpt/predictions.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,f in zip(axes,[0,.05]):
        g=mp[(mp.domain=="mfpt")&(mp.method=="ssl")&(mp.seed==17)&(mp.fraction==f)]
        ConfusionMatrixDisplay.from_predictions(g.true,g.pred,labels=[0,1,3],display_labels=["sain","int.","ext."],
                    normalize="true",ax=ax,cmap="Blues",colorbar=False)
        ax.set(title=f"SSL · {f:.0%} cible",xlabel="Classe prédite",ylabel="Classe réelle")
    finish(fig,"confusion_mfpt")
    fig,ax=plt.subplots(figsize=(8,4))
    worst=d[d.domain=="xjtu_15"].groupby(["methode","budget"]).log10_NASA.mean().unstack(0)
    worst.plot(ax=ax,marker="o");ax.set(xlabel="Fraction annotée",ylabel="Moyenne de log₁₀(NASA)",title="Trajectoires complètes, trois graines")
    finish(fig,"nasa_historique")
    fig,ax=plt.subplots(figsize=(10,3));ax.axis("off")
    for i,text in enumerate(["2 axes\n1 024 points","Deux vues\ndécalées","CNN 1D\n8 puis 16 canaux","Projection\n16 → 32 → 16","NT-Xent\nτ = 0,2"]):
        ax.text(.09+.20*i,.68,text,ha="center",va="center",transform=ax.transAxes,bbox=dict(boxstyle="round",fc="#dcefed",ec="#498481"))
        if i<4:ax.annotate("",(.207+.20*i,.68),(.16+.20*i,.68),xycoords="axes fraction",arrowprops=dict(arrowstyle="->"))
    ax.text(.5,.18,"Régression : représentation CNN (16) + âge en minutes / 100 → couche cachée (16) → RUL en minutes",ha="center",transform=ax.transAxes)
    finish(fig,"architecture_rul")

def projections(root,out,regression):
    meta=pd.read_csv(root/"data/donnees_transfert/xjtu.csv")
    x=torch.from_numpy(np.load(root/"data/donnees_transfert/xjtu.npz")["x"])
    ck=torch.load(root/"outputs/resultats_rul_brut/xjtu_0_17_5_ssl_gele.pt",weights_only=True)
    model=regression();model.load_state_dict(ck["state"])
    with torch.no_grad():v=model.encoder((x-ck["mean"])/ck["scale"]).numpy()
    train=~meta.bearing.isin(["Bearing1_1","Bearing1_2"])
    pca=PCA(n_components=2).fit(v[train])
    coords=pca.transform(v)
    fig,ax=plt.subplots(figsize=(7,4))
    for name,ids in meta.groupby("bearing").groups.items():
        ax.scatter(*coords[ids].T,s=9,label=name,alpha=.6)
    ax.set(xlabel="Composante 1",ylabel="Composante 2",title="Représentations SSL gelées · PCA ajustée sur le train");ax.legend()
    fig.tight_layout();fig.savefig(out/"pca.png",dpi=165);plt.close(fig)
