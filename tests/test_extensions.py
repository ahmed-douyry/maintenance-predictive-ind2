from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.analyse import rul_metrics
from extensions.preparer import TRUTH
class Metriques(unittest.TestCase):
    def test_exact_et_asymetrie(self):
        self.assertEqual(rul_metrics([3],[3])["NASA"],0)
        for pred in [7,30]:
            self.assertAlmostEqual(rul_metrics([20],[pred])["NASA"],np.e-1)
        self.assertGreater(rul_metrics([10],[20])["NASA"],rul_metrics([10],[0])["NASA"])
    def test_agregation(self):
        v=rul_metrics([15,30],[2,40])
        self.assertAlmostEqual(v["NASA"],2*np.expm1(1))
        self.assertAlmostEqual(v["NASA_moyen"],np.expm1(1))
        self.assertAlmostEqual(v["RMSE"],np.sqrt((169+100)/2))
        self.assertEqual(v["MAE"],11.5)
    def test_depassement(self):
        v=rul_metrics([0],[10000])
        self.assertTrue(np.isinf(v["NASA"]))
        self.assertAlmostEqual(v["log10_NASA"],1000/np.log(10))
    def test_cibles_tronquees(self):
        self.assertEqual(len(TRUTH),11)
        self.assertEqual(TRUTH["Bearing1_4"],339)

class Partitions(unittest.TestCase):
    def test_budgets_et_partitions(self):
        from pathlib import Path
        import pandas as pd
        root=Path(__file__).resolve().parents[1]
        marks=pd.read_csv(root/"outputs/resultats_rul_brut/annotations.csv.gz")
        for (dom,k,seed),sub in marks.groupby(["domain","pli","graine"]):
            m=pd.read_csv(root/f"data/donnees_transfert/{dom}.csv")
            if dom=="xjtu":
                names=sorted(m.bearing.unique())
                allowed=~m.bearing.isin([names[k],names[(k+1)%5]])
            else:allowed=m.split=="Learning_set"
            previous=set()
            for f,g in sub.groupby("budget"):
                ids=set(g.row)
                self.assertTrue(previous<=ids<=set(m.index[allowed]))
                self.assertEqual(len(ids),int(np.ceil(f*allowed.sum())))
                self.assertEqual(g.bearing.tolist(),m.loc[g.row,"bearing"].tolist())
                previous=ids
    def test_femto_endpoints(self):
        from pathlib import Path
        import pandas as pd
        p=Path(__file__).resolve().parents[1]/"data/donnees_transfert/femto.csv"
        m=pd.read_csv(p); g=m[m.split=="Test_set"]
        self.assertTrue(g.bearing.is_unique)
        self.assertEqual(set(g.bearing),set(TRUTH))
        np.testing.assert_allclose(g.rul_min,g.bearing.map(TRUTH)/60)

class Reprise(unittest.TestCase):
    def test_nasa_donnees_invalides(self):
        for true,pred in [([],[]),([1],[1,2]),([1],[np.inf]),([[1,2]],[[1,2]])]:
            with self.assertRaises(ValueError):
                rul_metrics(true,pred)

    def test_nasa_somme_par_roulement(self):
        real=np.array([10.,35.,7.,18.])
        pred=np.array([23.,22.,7.,17.])
        parts=[rul_metrics(real[i:i+2],pred[i:i+2]) for i in (0,2)]
        total=rul_metrics(real,pred)
        self.assertAlmostEqual(total["NASA"],sum(part["NASA"] for part in parts))
        self.assertAlmostEqual(total["NASA_moyen"],total["NASA"]/4)

    def test_acquisition_partagee_rejetee(self):
        from pathlib import Path
        import pandas as pd
        from extensions.acquisitions import partitions
        meta=pd.read_csv(Path(__file__).resolve().parents[1]/"data/csv/metadonnees_fenetres.csv")
        split=partitions(meta)
        self.assertEqual(split.groupby("record_id").split.nunique().max(),1)
        meta.loc[0,"load"]=1
        with self.assertRaisesRegex(ValueError,"acquisition"):
            partitions(meta)

    def test_xjtu_complet_couverture_et_voies(self):
        from pathlib import Path
        import pandas as pd
        root=Path(__file__).resolve().parents[1]
        full=root/"data/donnees_xjtu_completes"
        meta=pd.read_csv(full/"acquisitions.csv")
        x=np.load(full/"signaux.npz")["x"]
        self.assertEqual(x.shape,(9216,2,1024))
        self.assertTrue(np.isfinite(x).all())
        for _,g in meta.groupby("bearing"):
            np.testing.assert_array_equal(g.age_min,np.arange(len(g)))
            np.testing.assert_array_equal(g.rul_min,np.arange(len(g)-1,-1,-1))
        pilot=pd.read_csv(root/"data/donnees_transfert/xjtu.csv")
        self.assertEqual(meta.loc[meta.regime==1,"sha256"].to_list(),pilot.sha256.to_list())
        np.testing.assert_array_equal(x[meta.regime==1],np.load(root/"data/donnees_transfert/xjtu.npz")["x"])

    def test_mfpt_cible_seule_cohorte(self):
        from pathlib import Path
        import pandas as pd
        root=Path(__file__).resolve().parents[1]
        p=pd.read_csv(root/"outputs/resultats_transfert_reprise/comparaison/predictions.csv.gz")
        meta=pd.read_csv(root/"data/donnees_transfert/mfpt.csv")
        cohort=meta.index[meta.split=="test"]
        target=p[p.method=="scratch_cible"]
        self.assertEqual(target.groupby(["seed","fraction"]).ngroups,12)
        for _,g in target.groupby(["seed","fraction"]):
            np.testing.assert_array_equal(g.row,cohort)
            np.testing.assert_array_equal(g.true,meta.loc[cohort,"label"])


class TrajectoiresAnnotees(unittest.TestCase):
    def test_selections_et_scores_livres(self):
        from pathlib import Path
        import pandas as pd
        from extensions.analyse import group_rul
        from extensions.controle_reprise import same_scores
        from extensions.xjtu_complet import budgets_roulements

        root = Path(__file__).resolve().parents[1]
        out = root / "outputs/resultats_xjtu_trajectoires"
        meta = pd.read_csv(root / "data/donnees_xjtu_completes/acquisitions.csv")
        marks = pd.read_csv(out / "annotations.csv.gz").groupby(["pli", "graine", "budget"])
        self.assertEqual(marks.ngroups, 60)
        for fold in range(1, 6):
            train = meta.index[~meta.pli.isin([fold, fold % 5 + 1])].to_numpy()
            for seed in (17, 42, 2026):
                previous = set()
                for count, rows in budgets_roulements(meta, train, seed):
                    saved = marks.get_group((fold, seed, count))
                    np.testing.assert_array_equal(saved.row, rows)
                    np.testing.assert_array_equal(saved.bearing, meta.iloc[rows].bearing)
                    names = set(saved.bearing)
                    self.assertEqual(len(names), count)
                    self.assertTrue(previous < names)
                    previous = names
                    self.assertEqual(set(rows), set(meta.index[meta.bearing.isin(names)]))
                    self.assertEqual(meta.iloc[rows].regime.nunique(), min(count, 3))
        pred = pd.read_csv(out / "predictions.csv.gz")
        keys = ["methode", "budget", "graine"]
        truth = meta.set_index(["bearing", "age_min"])[["rul_min", "pli"]].sort_index()
        self.assertEqual(pred.groupby(keys).ngroups, 60)
        for _, g in pred.groupby(keys):
            actual = g.set_index(["bearing", "age_min"])[truth.columns].sort_index()
            pd.testing.assert_frame_equal(actual, truth)
        for grouping, filename in [(keys, "scores.csv"), (keys + ["bearing"], "scores_par_roulement.csv")]:
            same_scores(group_rul(pred, grouping), pd.read_csv(out / filename), grouping)
