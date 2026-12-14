"""Post-hoc partial identification with only disputed task labels allowed to vary."""

from collections import Counter
from r41_cases import EV, read, save, requests, flatten, group, require, route, sha
from r46_lock import verify
from audit_rule_validity import decode
import numpy as np

R = EV / "r46"


def main():
    verify()
    out = {}
    for s in "AB":
        req = requests(s)
        rows = flatten(req)
        disagreements = read(R / (s + "-agreement.json"))["disagreements"]
        # Conservative extension: if disputed in any variant, allow that slot to
        # be wrong in every 8-task request from the same family.
        byid = {r["id"]: r for r in req}
        disputes = {
            (byid[uid]["family"], i)
            for uid, i, *_ in disagreements
            if len(byid[uid]["tasks"]) == 8
        }
        groups = group(
            [
                i
                for i, r in enumerate(rows)
                if r["kind"] == "system" and r["width"] == 8
            ],
            lambda i: rows[i]["family"],
        )
        require(len(groups) == 64, "volume")
        methods = {}
        with np.load(R / (s + "-prob.npz"), allow_pickle=False) as src:
            for key in src.files:
                p = src[key]
                y = "action" if p.shape[1] == 3 else "execution"
                pred = decode(p)
                counts = Counter(n=len(groups))
                for f, g in groups.items():
                    suspect = {i for i in g if (f, rows[i]["slot"]) in disputes}
                    wrong = {i for i in g if pred[i] != rows[i][y]}
                    counts["lower"] += not wrong and not suspect
                    counts["upper"] += wrong <= suspect
                    counts["affected"] += bool(suspect)
                    counts["flagged_tasks"] += len(suspect)
                    counts["fixed_task_errors"] += len(wrong - suspect)
                    counts["fixed_retrieve_skip"] += sum(
                        rows[i]["action"] == "retrieve" and route(pred[i]) == "skip"
                        for i in set(g) - suspect
                    )
                    counts["fixed_retrieve_total"] += sum(
                        rows[i]["action"] == "retrieve" for i in set(g) - suspect
                    )
                methods[key] = counts
        out[s] = dict(
            methods=methods,
            disagreements=len(disagreements),
            ambiguous_slots=sorted(disputes),
        )
    save(R / "dispute-bounds.json", dict(code=sha(__file__), sources=out))
    for s, t in out.items():
        for k in ("S-M42", "L-A42"):
            print(s, k, t["methods"][k])


if __name__ == "__main__":
    main()
