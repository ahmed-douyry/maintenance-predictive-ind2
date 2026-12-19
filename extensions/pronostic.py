"""Expériences CPU sur fenêtres brutes, prédictions et modèles reproductibles."""
from pathlib import Path
from copy import deepcopy
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingRegressor

SEEDS=(17,42,2026)
BUDGETS=(.01,.05,.2,1.)
def load_domain(root,name):
    path=root/"data/donnees_transfert"
    meta=pd.read_csv(path/f"{name}.csv")
    x=torch.from_numpy(np.load(path/f"{name}.npz")["x"])
    assert len(meta)==len(x) and torch.isfinite(x).all()
    return meta,x

class Regression(nn.Module):
    def __init__(self, age_scale=100.0):
        super().__init__()
        self.age_scale = float(age_scale)
        self.encoder=nn.Sequential(nn.Conv1d(2,8,17,8,8),nn.GELU(),nn.Conv1d(8,16,9,4,4),
                                   nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(17,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x,age):
        return self.head(torch.cat([self.encoder(x),age[:,None]/self.age_scale],1)).flatten()

def contrastive(x,seed):
    torch.manual_seed(seed)
    enc=Regression().encoder
    projection=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
    opt=torch.optim.AdamW([*enc.parameters(),*projection.parameters()],lr=.002,weight_decay=1e-4)
    history=[]
    for step in range(200):
        batch=x[torch.randperm(len(x))[:32]]
        # Augmentations synchrones préservant l'amplitude (pas de scaling de gain).
        def view():
            n=batch.shape[2]
            shift=torch.randint(0,n,(len(batch),1,1))
            v=batch.gather(2,((torch.arange(n)+shift)%n).expand(-1,batch.shape[1],-1))
            v=v+0.02*torch.randn_like(v)
            mask_len=max(1,int(round(0.05*n)))
            starts=torch.randint(0,n-mask_len+1,(len(batch),1,1))
            pos=torch.arange(n).view(1,1,-1)
            return v.masked_fill((pos>=starts)&(pos<starts+mask_len),0.0)
        z=F.normalize(projection(enc(torch.cat([view(),view()]))),dim=1)
        logits=z@z.T/.2
        logits=logits.masked_fill(torch.eye(len(z),dtype=torch.bool),-1e9)
        loss=F.cross_entropy(logits,(torch.arange(len(z))+len(batch))%len(z))
        opt.zero_grad();loss.backward();opt.step()
        history.append(loss.item())
    return enc,history

def train_reg(x,age,y,ids,seed,encoder=None,frozen=False,initial=None,
              age_scale=100.0,target_scale=100.0,val_data=None,max_steps=300,patience=15):
    torch.manual_seed(seed)
    model=Regression(age_scale=age_scale)
    if initial is not None:model.load_state_dict(initial)
    if encoder is not None:model.encoder=deepcopy(encoder)
    model.encoder.requires_grad_(not frozen)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=1e-3)
    target_scale=float(target_scale)
    steps=max_steps if val_data is not None else 150
    best,best_loss,stale=deepcopy(model.state_dict()),float("inf"),0
    for step in range(1,steps+1):
        model.train()
        batch=ids[torch.randperm(len(ids))[:32].numpy()]
        loss=F.mse_loss(model(x[batch],age[batch]),y[batch]/target_scale)
        opt.zero_grad();loss.backward();opt.step()
        if val_data is not None and step%5==0:
            xv,av,yv=val_data
            model.eval()
            with torch.no_grad():
                val_loss=float(F.mse_loss(model(xv,av),yv/target_scale))
            if val_loss<best_loss-1e-6:
                best,best_loss,stale=deepcopy(model.state_dict()),val_loss,0
            else:
                stale+=1
                if stale>=patience:break
    if val_data is not None:
        model.load_state_dict(best)
    return model.eval()

def vibr_stats(x,age):
    a=x.numpy()
    rms=np.sqrt((a**2).mean(2))
    peak=np.abs(a).max(2)
    return np.column_stack([age,rms,peak,peak/np.maximum(rms,1e-9),kurtosis(a,axis=2)])

def experiment_rul(root,out):
    out.mkdir(parents=True,exist_ok=False)
    m,x=load_domain(root,"xjtu")
    fm,fx=load_domain(root,"femto")
    folds=sorted(m.bearing.unique())
    predictions=[];curves=[];members=[]
    torch.set_num_threads(1)
    for k,bearing in enumerate(folds):
        val=folds[(k+1)%len(folds)]
        tr=np.flatnonzero(~m.bearing.isin([bearing,val]))
        va=np.flatnonzero(m.bearing==val)
        te=np.flatnonzero(m.bearing==bearing)
        mean=x[tr].mean((0,2),keepdim=True)
        scale=x[tr].std((0,2),keepdim=True).clamp_min(1e-8)
        z=(x-mean)/scale
        src_age=torch.tensor(m.age_min.values,dtype=torch.float32)
        src_y=torch.tensor(m.rul_min.values,dtype=torch.float32)
        src_age_scale=max(float(src_age[tr].max()),1.0)
        src_target_scale=max(float(src_y[tr].max()),1.0)
        for seed in SEEDS:
            encoder,h=contrastive(z[tr],seed)
            curves.extend((k,seed,i,v) for i,v in enumerate(h))
            for domain,meta,raw,w,train,val_idx,test in [
                    ("xjtu",m,x,z,tr,va,te),
                    ("femto",fm,fx,(fx-mean)/scale,np.flatnonzero(fm.split=="Learning_set"),
                     None,np.flatnonzero(fm.split=="Test_set"))]:
                if domain=="femto" and k!=0:continue
                age=torch.tensor(meta.age_min.values,dtype=torch.float32)
                y=torch.tensor(meta.rul_min.values,dtype=torch.float32)
                val_data=(w[val_idx],age[val_idx],y[val_idx]) if val_idx is not None else None
                features=vibr_stats(raw,age)
                perm=np.random.default_rng(seed).permutation(train)
                for fraction in BUDGETS:
                    ids=perm[:int(np.ceil(fraction*len(train)))]
                    members.extend((domain,k,seed,fraction,int(i),meta.bearing[i]) for i in ids)
                    obs=meta.iloc[ids].drop_duplicates("bearing")
                    median=np.median(obs.age_min+obs.rul_min)
                    gb=GradientBoostingRegressor(n_estimators=60,max_depth=2,random_state=seed).fit(features[ids],y[ids])
                    stem=f"{domain}_{k}_{seed}_{int(fraction*100)}"
                    joblib.dump(gb,out/(stem+"_gb.joblib"),compress=3)
                    estimates={"mediane":median-age[test].numpy(),"gb":gb.predict(features[test])}
                    methods=["scratch","ssl_gele","ssl_ajuste"] + (["transfert_complet"] if domain=="femto" else [])
                    for method in methods:
                        model_input,center,spread=w,mean,scale
                        age_scale,target_scale=src_age_scale,src_target_scale
                        if method=="scratch" and domain=="femto":
                            center=raw[train].mean((0,2),keepdim=True)
                            spread=raw[train].std((0,2),keepdim=True).clamp_min(1e-8)
                            model_input=(raw-center)/spread
                            age_scale=max(float(age[train].max()),1.0)
                            target_scale=max(float(y[train].max()),1.0)
                        if method=="transfert_complet":
                            src_ck=torch.load(out/f"xjtu_0_{seed}_100_ssl_ajuste.pt",weights_only=True)
                            initial=src_ck["state"]
                            age_scale=float(src_ck.get("age_scale",src_age_scale))
                            target_scale=float(src_ck.get("target_scale",src_target_scale))
                        else:
                            initial=None
                        model=train_reg(model_input,age,y,ids,seed,encoder if method.startswith("ssl_") else None,
                                        method=="ssl_gele",initial,age_scale=age_scale,target_scale=target_scale,
                                        val_data=val_data)
                        torch.save(dict(state=model.state_dict(),mean=center,scale=spread,
                                        age_scale=age_scale,target_scale=target_scale),out/(stem+"_"+method+".pt"))
                        with torch.no_grad():estimates[method]=model(model_input[test],age[test]).numpy()*target_scale
                        if domain=="xjtu" and k==0 and fraction==1 and method=="ssl_ajuste":
                            j=np.flatnonzero(fm.split=="Test_set")
                            with torch.no_grad():
                                pred=model((fx[j]-mean)/scale,torch.tensor(fm.age_min.values[j],dtype=torch.float32)).numpy()*target_scale
                            predictions.append(fm.iloc[j].assign(domain="femto",pli=k,graine=seed,budget=0,
                                    methode="direct",prediction_min=np.maximum(0,pred)))
                    for name,estimate in estimates.items():
                        predictions.append(meta.iloc[test].assign(domain=domain,pli=k,graine=seed,budget=fraction,
                                            methode=name,prediction_min=np.maximum(0,estimate)))
    pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    pd.DataFrame(members,columns=["domain","pli","graine","budget","row","bearing"]).to_csv(out/"annotations.csv.gz",index=False)
    pd.DataFrame(curves,columns=["pli","graine","step","loss"]).to_csv(out/"convergence.csv",index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie", type=Path, help="Nouveau dossier de résultats")
    experiment_rul(Path(__file__).resolve().parents[1], parser.parse_args().sortie)
