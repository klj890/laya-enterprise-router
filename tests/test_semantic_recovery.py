"""R30 offline numerical checks and archived decision replay."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"reports/evidence/semantic-recovery-2026-12-12"


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import semantic_recovery as study
            import audit_semantic_recovery as audit
            import time_semantic_recovery as speed
            import export_recovery_equations as equations
            cls.s,cls.a,cls.b,cls.eq = study,audit,speed,equations
            cls.saved = study.load(DATA/"results.json")
        finally:
            sys.path.pop(0)

    def test_balanced_logistic(self):
        x = np.array([[-1.],[1.],[1.],[1.]])
        (w,b),info = self.s.logistic(x,[False,True,True,True])
        self.assertAlmostEqual(b,0.,places=8)
        self.assertAlmostEqual(1/(1+np.exp(w[0])),.001*w[0],places=8)
        self.assertLess(info["grad"],1e-9)
        self.assertTrue(np.isfinite(self.s.sigmoid(np.array([-1e4,1e4]))).all())
        with self.assertRaises(ValueError):
            self.s.logistic(x,[True]*4)

    def test_no_validation_fit(self):
        with self.assertRaises(ValueError):
            self.s.fit(np.array([[1.],[-1.]]),[dict(split="train"),dict(split="validation")])

    def test_only_veto(self):
        self.assertEqual(self.a.route(["skip","retrieve","clarify","retrieve"],
                         [[1,-1],[-1,0],[1,1],[1,-1]]),["clarify","retrieve","clarify","clarify"])
        q,j = np.array([[1.],[1.]]),np.array([[-1.],[-1.]])
        _,f = self.s.scores((np.ones(1),0.),q,j,[False,True])
        np.testing.assert_array_equal(f,[1.,-1.])

    def test_sampling(self):
        rows = [dict(group_id=f"{d}/{g}",domain=d,label=l)
                for d in range(4) for g in range(100) for l in self.s.old.LABELS]
        ii = self.s.sample(rows)
        self.assertEqual(ii,self.s.sample(rows))
        self.assertEqual(len(ii),300)
        self.assertEqual({sum(rows[i]["domain"]==d for i in ii) for d in range(4)},{75})
        self.assertEqual(len({rows[i]["group_id"] for i in ii}),100)

    def test_batch_equivalence(self):
        heads = dict(T=(np.ones(1),0.),J=(np.ones(1),0.),
                     W=(np.zeros((1,3)),np.array([1.,0.,0.])),
                     Joint=(np.zeros((1,3)),np.array([0.,1.,0.])))
        x = np.array([[1.],[-1.],[1.],[1.],[1.],[-1.]])
        self.assertEqual(self.b.predict(heads,(np.ones(1),0.),x,[False,True,True]),
                         [["retrieve",False],["skip",True],["clarify",False]])

    def test_replay(self):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            panels = self.a.quality(DATA)
            self.assertEqual(panels,self.saved["panels"])
            self.assertEqual(self.a.ablations(DATA,panels),self.saved["followup"])
            self.assertEqual(self.a.timing(DATA,panels),self.saved["timing"])
        finally:
            sys.path.pop(0)

    def test_negative_results_preserved(self):
        p = self.saved["panels"]["language"]
        self.assertEqual(p["actions"]["CL"],["clarify"]*108)
        self.assertEqual(p["language"]["DL"]["paired"],3)
        self.assertEqual(p["metrics"]["DL"]["complete"],0)
        self.assertEqual(self.saved["panels"]["independent"]["metrics"]["DL"]["passed"],16)

    def test_equations(self):
        text = self.eq.render()
        self.assertTrue(text.startswith((ROOT/"reports/mathematical-methods-r29.tex").read_text().rstrip()))
        self.assertEqual(text,(ROOT/"reports/mathematical-methods-r30.tex").read_text())
        self.assertEqual(text.count(r"\label{laya:"),102)
