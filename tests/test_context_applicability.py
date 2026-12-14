"""Independent denominator, paired, formula and reconstruction checks for R27."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/evidence/context-applicability-2026-12-12"


class ApplicabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import audit_context_applicability as audit
            import compare_applicability_paths as path
            import export_applicability_equations as eq
            cls.audit,cls.path,cls.eq = audit,path,eq
            cls.results = audit.load(DATA/"results.json")
        finally:
            sys.path.pop(0)

    def test_route_no_labels(self):
        r = dict(q=[0,0,1],h=[0,1,0],present=True,t=0,j=0)
        self.assertEqual(self.audit.route(r)[0]["G"],"skip")
        for k,v in (("t",-1),("j",-1),("present",False)):
            self.assertEqual(self.audit.route({**r,k:v})[0]["G"],"clarify")
        self.assertEqual(self.audit.route(r),self.audit.route(dict(r,is_focus=False,gold="retrieve")))
        with self.assertRaises(ValueError):
            self.audit.route(dict(r,h=[float("nan")]*3))

    def test_oracle_is_per_item(self):
        rows=[dict(request="r",family="f",panel="example",id=i,gold="retrieve") for i in range(2)]
        a=["skip","retrieve"]
        b=a[::-1]
        out=self.audit.paired(rows,a,b,b)
        self.assertEqual((out["ceiling"],out["delta"]),(1,0))
        with self.assertRaises(ValueError):
            self.audit.paired(rows,a,b,["clarify"]*2)

    def test_replay(self):
        self.assertEqual(self.audit.audit(DATA),self.results)
        local=self.audit.load(DATA/"local.json")
        self.assertEqual(local["labels"],["retrieve","skip","clarify"])
        self.assertEqual(len(local["smoke"]),8)
        self.assertEqual(sum(len(v) for v in local["scores"].values()),1630)
        self.assertEqual(self.results["repeat"]["decisions"],0)

    def test_d3_denominators(self):
        for order,arms in self.results["d3"].items():
            for arm,d in arms.items():
                v=d["metrics"]
                self.assertEqual(v["focus"]["n"]+v["anchors"]["n"],336)
                self.assertEqual(d["calls"],336+v["selected"])
                self.assertEqual(v["passed"],sum(v["bins"].values()))
                self.assertLessEqual(v["passed"],d["pairs"]["ceiling"])
                self.assertEqual(v["passed"]-arms["direct"]["metrics"]["passed"],
                                 len(d["pairs"]["gained"])-len(d["pairs"]["lost"]))

    def test_path_attribution(self):
        paths=self.path.study(DATA)
        self.assertEqual(paths,self.audit.load(DATA/"paths.json"))
        for row in paths["orders"].values():
            d=row["attribution"]
            self.assertEqual(d["total"],d["task"]+d["background"])
            for p in row["paths"].values():
                self.assertEqual(sum(p["blocked"].values())+p["metrics"]["passed"],72)
                self.assertEqual(sum(p["wrong"].values())+p["metrics"]["correct"],336)

    def test_template_coverage(self):
        r=self.audit.load(DATA/"templates.json")
        ids=[i for q in r["by_task"] for i in q["ids"]]
        self.assertCountEqual(ids,self.results["panels"]["independent"]["ids"])
        self.assertEqual(sum(q["actions"].get("clarify_skip",0) for q in r["by_task"]),
                         self.results["panels"]["independent"]["metrics"]["G"]["errors"]["clarify_skip"])

    def test_required_segments_outrank_distractors(self):
        scores=[.9,.8,-.1,-.2, .4,-.5,.6,-.1]
        result=self.audit.multi_metrics(scores,threshold=0)
        self.assertEqual(result["exact_task_sets"],2)
        self.assertEqual(result["both_required_rank_above_distractors"],2)
        self.assertEqual(result["complete_request_ranking"],1)
        scores[2]=scores[1]
        self.assertEqual(self.audit.multi_metrics(scores)["both_required_rank_above_distractors"],1)

    def test_legacy_correction_scope(self):
        old=self.audit.load(DATA.parent/"crossed-evidence-relevance-development-2026-11-29.json")
        new=self.audit.load(DATA/"november-replay.json")
        for k,arm in new["results"].items():
            for field in ("both_required_rank_above_distractors","complete_request_ranking"):
                arm["multipassage"][field]=old["results"][k]["multipassage"][field]
        self.assertEqual(old,new)
        before=self.audit.load(DATA/"results-before-ranking-fix.json")
        for key in ("panels","d3","repeat","timing"):
            self.assertEqual(before[key],self.results[key])

    def test_tex(self):
        tex=self.eq.render()
        self.assertTrue(tex.startswith((ROOT/"reports/mathematical-methods-r26.tex").read_text()))
        self.assertEqual(tex,(ROOT/"reports/mathematical-methods-r27.tex").read_text())
