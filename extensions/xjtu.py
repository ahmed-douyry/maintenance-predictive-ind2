"""Convertir le dossier 35Hz12kN de l'archive officielle en fenêtres compactes."""
import sys
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np

def prepare(folder):
    rows,windows=[],[]
    for b,n in enumerate([123,161,158,122,52],1):
        bearing=f"Bearing1_{b}"
        for i in range(1,n+1):
            p=folder/bearing/f"{i}.csv"
            frame=pd.read_csv(p,nrows=1024)
            assert list(frame)==["Horizontal_vibration_signals","Vertical_vibration_signals"] and len(frame)==1024
            windows.append(frame.to_numpy(dtype="float32").T)
            rows.append((bearing,i-1,n-i,str(p.relative_to(folder)),sha256(p.read_bytes()).hexdigest()))
    out=Path(__file__).resolve().parents[1]/"data/donnees_transfert"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=["bearing","age_min","rul_min","file","sha256"]).to_csv(out/"xjtu.csv",index=False)
    np.savez_compressed(out/"xjtu.npz",x=np.stack(windows))
if __name__=="__main__":prepare(Path(sys.argv[1]))
