"""Protocol tests for R26. All experimental observations come from the archived panels."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"reports/evidence/object-isolation-2026-12-12"


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import audit_object_isolation as audit
            import build_object_isolation as build
            import object_isolation_metrics as metrics
            import export_object_equations as eq
            import rank_object_segments as rank
            cls.rank=rank
            cls.audit,cls.build,cls.metrics,cls.eq=audit,build,metrics,eq
        finally:
            sys.path.pop(0)

    def test_all_visible_masks(self):
        calls=self.audit.load(DATA/"requests26.json")
        refs=self.audit.load(DATA/"local-map.json")
        old=self.audit.load(self.build.OLD/"inputs.json")
        self.assertEqual(self.build.sha(DATA/"requests26.json"),self.audit.REQUESTS)
        self.assertEqual(len(calls),3768)
        self.assertEqual(len(refs),432)
        for c in calls:
            self.assertEqual(set(c),{"questions","state"})
        for ref in refs:
            for order in ref["orders"]:
                self.assertEqual(len(order["selector"]),2**len(ref["segments"]))
                self.assertEqual(calls[order["selector"][-1]]["state"],old[ref["index"]]["state"])

    def test_gate_is_label_free(self):
        self.assertEqual(self.audit.mask(["yes","no","yes"]),5)
        self.assertEqual(self.audit.mask(["no","no"]),0)
        self.assertIsNone(self.audit.pick("unknown"))
        self.assertEqual(self.metrics.decision(None,[True,True]),"clarify")
        self.assertEqual(self.metrics.decision(1,[True,False]),"retrieve")
        self.assertEqual(self.metrics.decision(0,[True,False]),"skip")

    def test_unchanged_object_can_still_be_wrong(self):
        d=self.audit.load(DATA/"local.json")["arms"]["shared"]["rows"]
        corrupted=[dict(r,object=None,action="clarify") for r in d]
        out=self.metrics.score(corrupted)
        self.assertEqual((out["changed"],out["fixed_correct"],out["objects"]),(0,0,8))
        with self.assertRaises(ValueError):
            self.metrics.score(corrupted[:-1])

    def test_encoder_forwards_and_replay(self):
        a,b=[self.audit.load(DATA/f)["arms"] for f in ("local.json","local-repeat.json")]
        for key in a:
            for run in (a,b):
                self.assertEqual(self.metrics.score(run[key]["rows"]),run[key]["metrics"])
                self.assertEqual({q["forwards"] for q in run[key]["rows"]},{2 if key=="separate" else 1})
            for field in ("id","object","rules","action"):
                self.assertEqual([r[field] for r in a[key]["rows"]],[r[field] for r in b[key]["rows"]])
        self.assertEqual([r["scores"] for r in a["shared"]["rows"]],[r["scores"] for r in a["separate"]["rows"]])

    def test_counterbalance(self):
        data=self.audit.load(DATA/"paired-time.json")
        self.assertEqual(len(data["rows"]),192)
        for i in range(3):
            rows=[r for r in data["rows"] if r["block"]==i]
            self.assertEqual(len(set(r["id"] for r in rows)),64)
            self.assertEqual(sum(r["first"]=="shared" for r in rows),32)

    def test_paired_denominator(self):
        rows=[dict(id="x",focus=True,action="retrieve",gold="skip"),
              dict(id="y",focus=False,action="skip",gold="skip")]
        b=[dict(rows[0],action="skip"),dict(rows[1],action="clarify")]
        r=self.audit.compare(rows,b)
        self.assertEqual(r["all"],dict(gained=1,lost=1))
        self.assertEqual(r["focus"]["gained"],1)
        self.assertEqual(r["other"]["lost"],1)
        with self.assertRaises(ValueError):
            self.audit.compare(rows,b[::-1])

    def test_cloud_replay(self):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            results=self.audit.audit(DATA)
        finally:
            sys.path.pop(0)
        self.assertEqual(results,self.audit.load(DATA/"results.json"))
        self.assertEqual(results["telemetry"]["matched"],800)
        for panels in results["orders"].values():
            for item in panels["N_dev"]["records"]["auto"]:
                self.assertIn(item["mask"],range(16))
            self.assertEqual(len(panels["independent"]["records"]["auto"]),336)

    def test_ranking_includes_unknown(self):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            results=self.rank.ranking(DATA)
        finally:
            sys.path.pop(0)
        self.assertEqual(results,self.audit.load(DATA/"ranking.json"))
        for value in results.values():
            self.assertEqual(value["present"],56)
            self.assertEqual(sum(not r["oracle"] for r in value["records"]),8)
            for r in value["records"]:
                self.assertEqual(r["mask"],1 << r["scores"].index(max(r["scores"])))

    def test_equation_append(self):
        tex=self.eq.render()
        self.assertTrue(tex.startswith((ROOT/"reports/mathematical-methods-r25.tex").read_text()))
        self.assertEqual(tex,(ROOT/"reports/mathematical-methods-r26.tex").read_text())
