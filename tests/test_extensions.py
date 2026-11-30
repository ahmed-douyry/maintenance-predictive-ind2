import unittest
import numpy as np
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
        marks=pd.read_csv(root/"resultats_rul_brut/annotations.csv.gz")
        for (dom,k,seed),sub in marks.groupby(["domain","pli","graine"]):
            m=pd.read_csv(root/f"donnees_transfert/{dom}.csv")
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
        p=Path(__file__).resolve().parents[1]/"donnees_transfert/femto.csv"
        m=pd.read_csv(p); g=m[m.split=="Test_set"]
        self.assertTrue(g.bearing.is_unique)
        self.assertEqual(set(g.bearing),set(TRUTH))
        np.testing.assert_allclose(g.rul_min,g.bearing.map(TRUTH)/60)
