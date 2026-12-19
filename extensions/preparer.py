"""Préparer les échantillons des bancs externes, depuis la racine du dépôt."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from io import BytesIO
from hashlib import sha256, sha1
from math import gcd
import json
from urllib.request import urlopen
import time
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

OUT = Path(__file__).resolve().parents[1] / "data/donnees_transfert"
MFPT = "mathworks/RollingElementBearingFaultDiagnosis-Data"
PHM = "Lucky-Loek/ieee-phm-2012-data-challenge-dataset"
REVS = {MFPT:"d3efefb6ce84fa1ee6c0311f80f7c89cf903ad1d",PHM:"129d43e0aa71e1da992bb4c0f69d54fd990c58cf"}

def get(url):
    for attempt in range(4):
        try:
            with urlopen(url,timeout=45) as stream:
                return stream.read()
        except OSError:
            if attempt == 3: raise
            time.sleep(attempt + 1)

def inventory(repo):
    data=json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{REVS[repo]}?recursive=1"))
    assert not data["truncated"]
    return {x["path"]:x["sha"] for x in data["tree"] if x["type"]=="blob"}

def blob(repo,path,tree):
    url=f"https://raw.githubusercontent.com/{repo}/{REVS[repo]}/{path}"
    raw=get(url)
    assert sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==tree[path]
    return raw

def save(name,parts):
    signals,metadata=zip(*parts)
    np.savez_compressed(OUT/f"{name}.npz",x=np.concatenate(signals).astype("float32"))
    pd.concat(metadata,ignore_index=True).to_csv(OUT/f"{name}.csv",index=False)

def mfpt():
    tree=inventory(MFPT)
    def extract(path):
        raw=blob(MFPT,path,tree)
        mat=loadmat(BytesIO(raw),simplify_cells=True)["bearing"]
        fs=int(mat["sr"])
        g=gcd(fs,12000)
        wave=resample_poly(mat["gs"].ravel(),12000//g,fs//g)
        n=len(wave)//1024
        label=0 if "baseline" in path else 1 if "Inner" in path else 3
        return wave[:1024*n].reshape(n,1024),pd.DataFrame(dict(file=path,split=path.split("_")[0],
                label=label,fs=fs,window=np.arange(n),sha256=sha256(raw).hexdigest()))
    with ThreadPoolExecutor(4) as pool:
        save("mfpt",pool.map(extract,sorted(p for p in tree if p.endswith(".mat"))))

# Table 3, IEEE PHM 2012 Challenge Details (secondes).
TRUTH = dict(zip(["Bearing1_"+str(i) for i in range(3,8)] +
                 ["Bearing2_"+str(i) for i in range(3,8)] + ["Bearing3_3"],
                 [5730,339,1610,1460,7570,7530,1390,3090,1290,580,820]))

def femto():
    tree=inventory(PHM)
    paths=sorted(p for p in tree if "/acc_" in p)
    groups={}
    for p in paths: groups.setdefault(p.rsplit("/",1)[0],[]).append(p)
    jobs=[]
    for group,files in groups.items():
        split,bearing=group.split("/")
        if split=="Full_Test_Set":continue
        full=files if split=="Learning_set" else groups["Full_Test_Set/"+bearing]
        if split=="Test_set":
            assert [p.split("/")[-1] for p in files]==[p.split("/")[-1] for p in full[:len(files)]]
        for i in (sorted(set(range(0,len(files),30))|{len(files)-1}) if split=="Learning_set" else [len(files)-1]):
            jobs.append((files[i],i,len(full),split,bearing))
    def extract(job):
        path,i,total,split,bearing=job
        raw=blob(PHM,path,tree)
        sep=";" if b";" in raw.splitlines()[0] else ","
        values=np.loadtxt(BytesIO(raw),delimiter=sep,usecols=(4,5),max_rows=1024)
        assert values.shape==(1024,2)
        return values.T[None],pd.DataFrame([dict(file=path,bearing=bearing,split=split,age_min=i/6,
            rul_min=TRUTH[bearing]/60 if split=="Test_set" else (total-i-1)/6,sha256=sha256(raw).hexdigest())])
    with ThreadPoolExecutor(8) as pool: save("femto",pool.map(extract,jobs))

if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mfpt()
    femto()
