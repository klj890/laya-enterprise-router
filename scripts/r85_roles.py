"""Generate paired fit-only examples. No confirmation data."""

from r73_train import expand, QUESTIONS, STATES
from r52_evaluate import ROOT, read, write

D = ROOT / "reports/evidence/r92"


def generate(fam, role):
    items = []
    for i, f in enumerate(fam):
        a, b = "夏橙", "冬梨"
        n = ("JL", "TT", "MF", "YG")[i % 4] + str(20 + i)
        m = ("BA", "GR", "EX", "IC")[i % 4] + str(60 + i)
        for u in QUESTIONS:
            for h in (*STATES, "swap"):
                if h == "swap" and u.startswith("l"):
                    continue
                for j in (0, 1):
                    code = n if role and j else a
                    wrong = m if role and j else b
                    x = wrong if h == "swap" else code
                    source = "业务记录" if u.startswith("l") else "规程"
                    q = [
                        f"就{source}{code}而言，",
                        f"问的是{code}这份{source}。",
                        f"{source}《{code}》：",
                        f"参考{source} {code}，",
                    ][i % 4] + f[u]
                    if j:
                        q = (f"对话编号【{m}】 " if role else "想请教一下，") + q
                    block = f["valid" if h == "swap" else h]
                    context = [
                        f"{x} 规程内容：",
                        f"制度代号{x}。",
                        f"《{x}》标准，",
                        f"以下依据{x}文件。",
                    ][i % 4] + block
                    y = (
                        "live_tool"
                        if u.startswith("l")
                        else "direct"
                        if h == "valid"
                        else "retrieve"
                    )
                    items.append(
                        dict(
                            q=q,
                            h=context,
                            execution=y,
                            rid=f"aug/{i}/{u}/{h}/{j}",
                            family=f["family"],
                        )
                    )
        for state in ("none", "one", "two"):
            for j in (0, 1):
                x, z = (n, m) if role and j else (a, b)
                obj = ["单据", "申请", "记录", "工单", "项目", "任务"][i % 6]
                h = dict(
                    none="",
                    one=f"刚才说的是{obj}{x}。",
                    two=f"{obj}{x}和{z}都在手上，还没选。",
                )[state]
                q = [
                    "它办完了吗？",
                    "帮忙看一下这个到哪一步了？",
                    "那条目前啥状态？",
                    "查下它的处理进度。",
                    "这个弄得怎么样了？",
                    "想查它现在的情况。",
                ][i % 6]
                if j:
                    q = (f"消息标记[{m}] " if role else "麻烦问下，") + q
                items.append(
                    dict(
                        q=q,
                        h=h,
                        execution="live_tool" if state == "one" else "clarify",
                        rid=f"aug/{i}/ref/{state}/{j}",
                        family=f["family"],
                    )
                )
    assert len(items) == 2016
    return items


def build():
    fam = read(D.parent / "r82/train.json")
    a, b = generate(fam, False), generate(fam, True)
    assert [(r["execution"], r["rid"]) for r in a] == [
        (r["execution"], r["rid"]) for r in b
    ]
    return dict(repeat=a, roles=b, common=expand(fam, "cross"))


if __name__ == "__main__":
    write(D / "extra.json", build())
