"""R28: split, score, replay and timing checks without accessing reserved data."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"reports/evidence/factor-readouts-2026-12-12"


class FactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import audit_factor_readouts as audit
            import export_factor_equations as eq
            cls.a,cls.eq=audit,eq
            cls.results=audit.load(DATA/"results.json")
        finally:
            sys.path.pop(0)

    def test_hierarchy(self):
        a=self.a.actions
        self.assertEqual(a(dict(missing=0,retrieve=1))["P"],"clarify")
        self.assertEqual(a(dict(missing=-1,retrieve=0))["P"],"retrieve")
        self.assertEqual(a(dict(B=-1,S=1))["BS"],"clarify")
        self.assertEqual(a(dict(B=0,S=0))["BS"],"skip")
        self.assertEqual(a(dict(B=1,S=-1))["BS"],"retrieve")

    def test_mask(self):
        r=dict(present=True,J=0,T=0)
        self.assertTrue(self.a.gate(r))
        for k,x in (("present",False),("J",-1),("T",-1)):
            self.assertFalse(self.a.gate({**r,k:x,"is_focus":True,"gold":"skip"}))

    def test_folds(self):
        d=self.a.load(DATA/"local.json")["folds"]
        self.assertEqual(self.a.folds(d),self.results["folds"])
        with self.assertRaises(ValueError):
            self.a.folds(d[:-1])
        split=[*d]
        split[0]=dict(split[0],family=split[-1]["family"])
        with self.assertRaises(ValueError):
            self.a.folds(split)

    def test_unselected(self):
        for split in ("train","dev"):
            b,s,v=self.a.factors(split)
            self.assertEqual(len(v),24)
            self.assertEqual(len([x for x in s if x is None]),8)
            self.assertTrue(all(i or j is None for i,j in zip(b[-64:],s[-64:])))
        self.assertEqual(self.results["probes"]["N_dev"]["S"]["n"],56)

    def test_replay(self):
        r=self.a.quality(DATA)
        self.assertEqual(sum(p["replayed"] for p in r["panels"].values()),1422)
        r["repetition"]=self.a.repetition(r)
        r["timing"]=self.a.bench(DATA,r)
        self.assertEqual(r,self.results)
        for k,v in r["repetition"]["arms"].items():
            self.assertEqual(v["contains"]+v["other"],r["panels"]["independent"]["metrics"][k]["passed"])

    def test_timings(self):
        for runs in self.results["timing"].values():
            self.assertEqual(len(runs),2)
            for r in runs:
                self.assertEqual([r["bins"][k]["n"] for k in ("2","4","8")],[24]*3)
                self.assertEqual(r["requests"]["n"],72)
                self.assertAlmostEqual(r["requests"]["items_s"]*r["requests"]["total_s"],336)
                self.assertGreater(r["driver"],0)
            self.assertEqual(runs[0]["items"]["n"],336)
            self.assertIsNone(runs[1]["items"])

    def test_formulae(self):
        tex=self.eq.render()
        self.assertTrue(tex.startswith((ROOT/"reports/mathematical-methods-r27.tex").read_text()))
        self.assertEqual(tex,(ROOT/"reports/mathematical-methods-r28.tex").read_text())
