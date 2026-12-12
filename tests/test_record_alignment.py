"""Pure checks for R19/R20 formulas and split reconstruction; no training rows generated."""
from itertools import product
from pathlib import Path
import sys
import unittest


class RecordAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(cls.root/"scripts"))
        try:
            import audit_record_alignment
            import audit_record_counterfactual
            import export_research_equations
            import validate_independent_records
            import validate_record_alignment
            cls.audit = audit_record_alignment
            cls.cf = audit_record_counterfactual
            cls.study = validate_record_alignment
            cls.ind = validate_independent_records
            cls.export = export_research_equations
        finally:
            sys.path.pop(0)

    def test_source_roles_and_scope(self):
        row = {"state":[dict(role="user",content="“甲”。无。"),dict(role="assistant",content="“乙”"),
                        dict(role="user",content="“丙”")], "projection_components":{"shared":"“丁”"}}
        self.assertEqual(self.study.sentences(row),["“甲”","“丁”"])
        self.assertEqual(self.study.sentences({"state":row["state"][1:]}),[])

    def test_scores_and_all_ties(self):
        for target, left, right in product(([],["a"],["b"]),range(3),range(3)):
            r = dict(target=target,names=[["a"],["b"]],lexical=[left,right],semantic=[-right,-left])
            flags = self.study.features(set(target),r["names"],r["lexical"],r["semantic"])
            for arm in flags:
                self.assertEqual(list(flags[arm]),self.audit.selector(r,arm))
                self.assertEqual(sum(flags[arm]),1)
            if left==right and target:
                self.assertTrue(all(v[0] for v in flags.values()))
        self.assertEqual(self.study.features({"a"},[],[],[])["E"],(0,0,0))

    def test_additive_scores_never_solve_checkerboard(self):
        for f,g,h,j in product((-1,0,1), repeat=4):
            cells = [f+h,f+j,g+h,g+j]
            self.assertEqual(cells[0]+cells[3]-cells[1]-cells[2],0)
            self.assertNotEqual([x>=0 for x in cells],[True,False,False,True])

    def test_interventions_do_not_use_character_sort_order(self):
        data = self.cf.rows()
        by_key = {(r["scenario_family_id"],r["case"],r["reverse"],r["target"]):r for r in data}
        first = data[0]["scenario_family_id"]
        for reverse,target in product((0,1),("a","b")):
            old = by_key[first,"both",reverse,target]
            new = by_key[first,"missing",reverse,target]
            self.cf.matching(old,new)
            with self.assertRaises(ValueError):
                self.cf.matching(old,old)

    def test_absent_target_and_ineligible(self):
        log = dict(target=["a"],names=[["b"]])
        self.assertEqual(self.ind.decision(log,"skip","sem",{}),"retrieve")
        for change in (dict(target=[]),dict(names=[]),dict(names=[["a","b"]]),
                       dict(names=[["a"],["a"]]),dict(target=["a","b"])):
            self.assertEqual(self.ind.decision({**log,**change},"clarify","sem",{}),"clarify")

    def test_no_validation_sourced_fit(self):
        obs = [(1,"skip"),(.5,"retrieve")]
        self.assertEqual(self.ind.fit(obs)["cut"],1)
        tied = self.ind.fit([(.5,"skip"),(.5,"retrieve")])
        self.assertGreater(tied["cut"],.5)
        for bad in ([],[(1,"skip")],obs+[(0,"clarify")],obs+[(float("nan"),"skip")]):
            with self.assertRaises(ValueError):
                self.ind.fit(bad)
        with self.assertRaises(ValueError):
            self.ind.train([{"id":"binding-validation-a","gold":"skip"}],
                           [{"names":[],"target":[]}],[0])

    def test_two_sufficient_records_are_representable(self):
        heads = {"sem":{"cut":.7}}
        logs = [dict(names=[["a"],["b"]],target=[t],semantic=[.9,.7],lexical=[1,2]) for t in "ab"]
        self.assertEqual([self.ind.decision(x,"clarify","sem",heads) for x in logs],["skip","skip"])
        self.assertEqual([self.ind.decision(x,"clarify","rank",heads) for x in logs],["skip","retrieve"])

    def test_nonseparable_f62(self):
        for positive,negative,cut in product((.2,.5,.8),repeat=3):
            if positive>=cut and negative<cut:
                self.assertGreater(positive,negative)

    def test_equation_editions(self):
        for v in (18,19,20):
            self.assertEqual(self.export.render(v),(self.root/f"reports/mathematical-methods-r{v}.tex").read_text())
        self.assertTrue(self.export.render(19).startswith(
            (self.root/"reports/mathematical-methods-r19-preregistered.tex").read_text()))
        self.assertEqual(self.export.render(20).count(r"\tag{"),66)

