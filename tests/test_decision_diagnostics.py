"""R25 protocol tests. No generated test rows are used to measure model performance."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"reports/evidence/decision-diagnostics-2026-12-12"


class DecisionDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"scripts"))
        try:
            import build_decision_diagnostics as build
            import run_decision_diagnostics as runner
            import audit_decision_diagnostics as audit
            import decision_text_control as control
            import export_decision_equations as eq
            import check_decision_transfer as transfer
            cls.transfer=transfer
            cls.build, cls.runner, cls.audit, cls.control, cls.eq = build, runner, audit, control, eq
        finally:
            sys.path.pop(0)

    def test_payload_boundaries(self):
        self.build.check_old()
        self.assertEqual(self.build.sha(BASE/"requests.json"),self.runner.REQUESTS)
        calls = self.audit.load(BASE/"requests.json")
        refs = self.audit.load(BASE/"local-map.json")
        self.assertEqual(len(calls),4499)
        self.assertEqual(len(refs),5360)
        self.assertEqual(set(r["call"] for r in refs),set(range(len(calls))))
        for call in calls:
            self.assertEqual(set(call),{"state","questions"})
        for i, row in enumerate(self.audit.load(self.build.OLD/"inputs.json")):
            self.assertEqual(calls[i]["state"],row["state"])
            self.assertEqual(tuple(calls[i]["questions"]["rag_action"]["criteria"]),self.audit.LABELS)

    def test_reversed_options(self):
        options=self.build.YES
        names=[list(self.build.question("判断",options,r)["probe"]["criteria"]) for r in (False,True)]
        self.assertEqual(names,[["yes","no"],["no","yes"]])
        p = {"yes":.4,"no":.6}
        self.assertEqual([self.runner.validate(p,k) for k in names],["no","no"])
        with self.assertRaises(ValueError):
            self.runner.validate({"no":1},names[0])

    def test_shape_and_terms(self):
        self.assertEqual(self.build.views("S-1 资料已齐？"),
                         dict(task="S-1 资料已齐？",han="资料已齐",shape="S-1 □□□□？"))

    def test_ambiguous_object_has_priority(self):
        self.assertEqual(self.audit.route(False,True),"clarify")
        self.assertEqual(self.audit.route(False,False),"clarify")
        self.assertEqual(self.audit.route(True,False),"retrieve")
        self.assertEqual(self.audit.route(True,True),"skip")
        self.assertEqual(self.audit.lookup("unknown",("yes","yes")),"clarify")
        self.assertEqual(self.audit.lookup("a",("no","yes")),"retrieve")
        self.assertEqual(self.audit.lookup("b",("no","yes")),"skip")

    def test_undefined_sufficiency(self):
        # With incorrect binding and no defined sufficiency target, substituting
        # true S must not secretly supply binding or repair the mistake.
        table={(1,"full",False):("clarify","skip"),
               (1,"bound",False):("no","yes"),(1,"enough",False):(None,"yes")}
        a=self.audit.actions(dict(index=1,panel="C_dev",gold="clarify"),table,False)
        self.assertEqual(a["true_S"],"skip")
        self.assertEqual(a["true_B"],"clarify")
        self.assertEqual(self.audit.both([(None,"yes","yes")])["total"],0)

    def test_gain_loss_and_flips(self):
        out=self.audit.paired_actions([("f","skip","retrieve","skip"),("f","retrieve","retrieve","skip"),
                                       ("f","clarify","skip","retrieve")])
        self.assertEqual((out["gained"],out["lost"],out["same"]),(1,1,0))
        v=self.audit.both([("yes","yes","yes"),("no","no","yes"),("no","yes","yes")])
        self.assertEqual((v["changed"],v["joint"]),(1,1))

    def test_no_match_and_ties(self):
        fn=self.control.match([("一二三","skip"),("四五六","retrieve")])
        pred=fn("甲乙丙")
        self.assertEqual(pred["tied"],2)
        self.assertEqual(pred["trigram"],"retrieve")
        self.assertEqual(fn("一二三")["trigram"],"skip")

    def test_formula_history(self):
        self.assertEqual(self.eq.render(),(ROOT/"reports/mathematical-methods-r25.tex").read_text())
        self.assertTrue(self.eq.render().startswith((ROOT/"reports/mathematical-methods-r24.tex").read_text()))

    def test_observed_replay_and_crossed_pairs(self):
        replay,table,_=self.audit.verify(BASE)
        self.assertEqual(replay["actions_changed"],0)
        self.assertEqual(replay["max_probability_delta"],0)
        self.assertEqual(len(table),5360)
        report=self.transfer.check(BASE)
        self.assertEqual(report,self.audit.load(BASE/"paired-transfer.json"))
        for order in ("normal","reverse"):
            counts=report[order]["rule_switch"]
            self.assertEqual(counts["total"],16)
            self.assertEqual(sum(counts[k] for k in ("conflict_correct","conflict_wrong_object","conflict_unknown")),16)
