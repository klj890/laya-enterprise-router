"""Algebraic and provenance checks. No validation examples created."""
from itertools import product
from pathlib import Path
import re
import sys
import unittest

import numpy as np


class ContextResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(cls.root/"scripts"))
        try:
            import audit_context_residual
            import audit_context_sources
            import audit_context_uncertainty
            import export_research_equations
            import validate_context_residual
            import validate_sibling_relevance
            cls.study = validate_context_residual
            cls.audit = audit_context_residual
            cls.sources = audit_context_sources
            cls.uncertainty = audit_context_uncertainty
            cls.sibling = validate_sibling_relevance
            cls.export = export_research_equations
        finally:
            sys.path.pop(0)

    def test_additive_and_interaction(self):
        q,h = np.eye(2), np.eye(2)[::-1]
        base = np.ones((1,2))
        views = self.study.residuals(q,h,q+h+base,q+base,h+base,base)
        np.testing.assert_array_equal(views["I"],np.zeros_like(q))
        np.testing.assert_array_equal(views["D"],h)
        views = self.study.residuals(q,h,q+h+base+3*q,q+base,h+base,base)
        np.testing.assert_allclose(views["I"],q)
        np.testing.assert_allclose(views["HI"]*np.sqrt(2),np.column_stack((h,q)))

    def test_partitions(self):
        rows = self.study.examples()
        jobs = self.study.partitions(rows)
        self.assertEqual(len(jobs),6)
        for field in ("fold","source"):
            seen = []
            for col,_,fit,held in jobs:
                if field!=col:
                    continue
                seen.extend(held)
                for key in ("scenario_family_id","conversation_id"):
                    self.assertTrue({rows[i][key] for i in fit}.isdisjoint(rows[i][key] for i in held))
            self.assertEqual(sorted(seen),list(range(108)))

    def test_bound_on_all_masks(self):
        rows = [dict(id=i,request_id=i//2,gold_action=1,final_action=int(i==1)) for i in range(4)]
        for flags in product((False,True),repeat=4):
            hits = [f or i==1 for i,f in enumerate(flags)]
            b = self.audit.bound(rows,flags)
            self.assertEqual(b["max_requests"],int(all(hits[:2]))+int(all(hits[2:])))
            self.assertEqual(b["max_items"],sum(hits))
        with self.assertRaises(ValueError):
            self.audit.bound(rows,[True])

    def test_competition(self):
        choose = self.sibling.choose
        for v in ([],[float("inf")],[float("nan")]):
            with self.assertRaises(ValueError):
                choose(v,"point")
        for rule in self.sibling.RULES:
            self.assertEqual(choose([-1],rule),[False])
            self.assertEqual(choose([0],rule),[True])
        self.assertEqual(choose([-2,-1,-1],"top"),[False,True,True])
        self.assertEqual(choose([-2,-1,-1],"capped"),[False]*3)
        self.assertEqual(choose([-4,-1,1],"relative"),[False,True,True])
        self.assertEqual(choose([-4,-1,1],"conservative"),[False,False,True])

    def test_shared_bound(self):
        for x,y in product(range(-3,4),repeat=2):
            for rule,expected in zip(self.sibling.RULES,
                    [min(x,y)>=0,x==y,x==y and x>=0,False,False],strict=True):
                self.assertEqual(all(self.sibling.choose([x,y],rule)),expected)

    def test_group_scope_and_order(self):
        rows = [dict(request=r,history=h,present=p) for r,h,p in
                [(1,1,True),(2,1,True),(1,2,True),(1,1,False),(1,1,True)]]
        scores = [1,1,1,10,2]
        wanted = [False,True,True,False,True]
        for step in (1,-1):
            self.assertEqual(self.sibling.route(rows[::step],scores[::step],"capped"),wanted[::step])

    def test_passage_order_and_support(self):
        values = [1,1,-1,-1,1,-1,1,-1]*8
        with self.assertRaises(ValueError):
            self.sibling.multi(values[:-1],"point")
        self.assertEqual(self.sibling.multi(values,"capped")["counts"]["exact_requests"],8)
        self.assertEqual(self.sibling.multi(values,"relative")["counts"]["shared_both"],0)

    def test_historical_source_locks(self):
        data,pairs = self.sources.study.archived()
        self.assertEqual([len(data[k]) for k in ("C_train","C_dev","N_train","N_dev")],[32,32,64,64])
        pairs["train"] = [("abc","xyz")]
        self.assertFalse(any(self.sources.study.isolation(pairs).values()))
        pairs["free"] = [("A B C","")]
        with self.assertRaises(ValueError):
            self.sources.study.isolation(pairs)

    def test_source_effects(self):
        for o,c,n,both in product(range(4),repeat=4):
            effect = self.sources.contribution(o,c,n,both)
            self.assertEqual(effect["C"]+effect["N"],both-o)
            self.assertEqual(effect["interaction"],(both-c)-(n-o))
            self.assertEqual(effect["C"],self.sources.contribution(o,n,c,both)["N"])

    def test_required_cells(self):
        data,_ = self.sources.study.archived()
        for name in ("C_dev","N_dev"):
            rows = data[name]
            gold = [v["label"] for v in rows]
            self.assertTrue(all(x["grid"] for x in self.sources.crossed(rows,gold,name).values()))
            for action in ("skip","retrieve","clarify"):
                result = self.sources.crossed(rows,[action]*len(rows),name)
                self.assertFalse(any(x["grid"] for x in result.values()))
            with self.assertRaises(ValueError):
                self.sources.crossed(rows[1:] if name=="C_dev" else rows[:2]+rows[3:],
                                     gold[1:] if name=="C_dev" else gold[:2]+gold[3:],name)

    def test_cluster_support(self):
        meta = [dict(id=i,request=i//2,family=str(i//4),gold="skip") for i in range(8)]
        def panel(errors):
            return dict(predictions=[dict(id=i,request_id=i//2,gold_action="skip",
                                          final_action="retrieve" if i in errors else "skip") for i in range(8)])
        result = self.uncertainty.contrast(meta,panel([0,1,2]),panel([1]),True)
        self.assertEqual((result["before"],result["after"],result["gained"]),(2,3,1))
        self.assertEqual(result["paired"]["clusters"],2)
        self.assertEqual(result["paired"]["status"],"insufficient_support")

    def test_equation_editions(self):
        prev = self.export.render(20)
        for v,n in [(21,69),(22,71),(23,73)]:
            tex = self.export.render(v)
            self.assertTrue(tex.startswith(prev))
            self.assertEqual(tex,(self.root/f"reports/mathematical-methods-r{v}.tex").read_text())
            tags = re.findall(r"\\tag\{(.*?)\}",tex)
            self.assertEqual(len(set(tags)),n)
            self.assertEqual(tags,re.findall(r"\\label\{laya:(.*?)\}",tex))
            prev = tex
