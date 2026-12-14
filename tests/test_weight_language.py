"""R29 checks. Do not open historical test splits in the development process."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"reports/evidence/weight-language-2026-12-12"


class WeightLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import audit_weight_language as audit
            import time_weight_language as speed
            import export_language_equations as equations
            cls.a,cls.s,cls.eq=audit,speed,equations
            cls.d=audit.load(DATA/"results.json")
        finally:
            sys.path.pop(0)

    def test_views(self):
        data=self.a.language()
        self.assertEqual(len(data),108)
        for i in range(0,108,9):
            g=data[i:i+9]
            self.assertEqual([r["kind"] for r in g],list(self.a.KINDS))
            self.assertEqual({r["action"] for r in g[:5]+g[8:]},{g[0]["action"]})
            self.assertEqual({r["action"] for r in g[5:8]},{"clarify"})
            self.assertEqual(g[5]["q"],g[8]["q"])
            self.assertFalse(g[5]["h"])
            self.assertTrue(g[8]["h"])
            for j in (3,4,6):
                self.assertRegex(g[j]["q"],r"[A-Za-z]{2,}")
                self.assertRegex(g[j]["q"],r"[一-龥]")

    def test_weight_identity(self):
        r=self.a.load(DATA/"fit.json")["train"]
        self.assertEqual(len(r["groups"]),27)
        self.assertEqual(sum(r["groups"].values()),1122)
        for v in r["loss"].values():
            self.assertGreater(v["variance"],0)
            self.assertAlmostEqual(v["full"]-v["centers"],v["variance"],places=10)
        with self.assertRaises(ValueError):
            self.a.fit(None,[dict(split="dev")],{})

    def test_language_pairs(self):
        for model,m in self.d["language"]["metrics"].items():
            r=m["by_kind"]
            for k in self.a.KINDS[1:5]:
                self.assertEqual(r[k]["correct"]-r["clean"]["correct"],r[k]["gained"]-r[k]["lost"])
                self.assertLessEqual(r[k]["gained"]+r[k]["lost"],r[k]["flip"])
            self.assertLessEqual(m["both"],min(r["missing"]["correct"],r["restored"]["correct"]))
            self.assertEqual(m["clarify_missed"],36-sum(r[k]["correct"] for k in self.a.KINDS[5:8]))

    def test_lazy_no_second_pass(self):
        np=self.a.np
        calls=[]
        def encode(rows):
            calls.append(len(rows))
            return np.ones((len(rows),1))
        heads={"W":(np.zeros((1,3)),np.array([0.,1.,0.])),
               "T":(np.ones(1),-2.)}
        out=self.s.schedule(heads,encode,[("q","h"),("u","")],"lazy")
        self.assertEqual(calls,[2])
        self.assertEqual(out,[("skip",False)]*2)

    def test_replay(self):
        self.assertEqual(self.d,self.a.audit(DATA))
        for p in self.d["quality"]["panels"].values():
            self.assertEqual(p["metrics"]["W"]["selected"],p["metrics"]["Center"]["selected"])
        for m in self.d["quality"]["panels"]["independent"]["metrics"].values():
            self.assertEqual(m["contains"]+m["other"],m["passed"])

    def test_timing_support(self):
        for k,runs in self.d["timing"].items():
            self.assertEqual(len(runs),2)
            for r in runs:
                self.assertEqual(r["hot"]["n"],72)
                self.assertEqual(sum(v["n"] for v in r["buckets"].values()),72)
                self.assertAlmostEqual(r["hot"]["items_s"]*r["hot"]["total_s"],336)
                self.assertEqual(r["hot"]["drift"],{"action":0,"gate":0})
            self.assertEqual(runs[0]["items"]["n"],336)
            self.assertIsNone(runs[1]["items"])

    def test_formulae(self):
        tex=self.eq.render()
        self.assertTrue(tex.startswith((ROOT/"reports/mathematical-methods-r28.tex").read_text()))
        self.assertEqual(tex,(ROOT/"reports/mathematical-methods-r29.tex").read_text())
