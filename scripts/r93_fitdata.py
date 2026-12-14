"""R93–96 synthetic training, never reading new confirmation prompts."""

from collections import Counter
from itertools import product
import math
from r73_train import RAW, CUE, STATES
from r52_evaluate import ROOT, read, write
from r87_features import IDENT, clean

D = ROOT / "reports/evidence/r102"
K = ROOT / "checkpoints/r102"
OLD = "consistent-split-restore-42"
NEW = "natural-cross-inv-ce-42"

# One previously assigned fit family per line. Match the field in the live record.
LIVE = """发布单 签名用了哪种算法
缓存节点 淘汰时跑的什么策略
构建单 打出来的文件是什么编码
上传任务 设置了多久清理原画
值班单 排给了哪个组
合并单 用的哪种合并方式
投递单 一共重发了几次
转码任务 成片装在哪种容器里
换证单 给它设的更新周期是多久
导出单 导出的文件是什么格式
安装任务 装到了哪个目录
建表单 建出来按什么单位分区
测温单 记录的最高温是多少
派车单 司机在哪交的车
检查单 签责任人的是哪个岗位
进场单 车最后在哪个窗口卸的货
留样单 留样保存了多久
维护单 是哪个班接的活
生产批次 拿什么封的口
告警单 通知是怎么发出去的
入库单 货放到了哪儿
洗涤批次 用了什么消毒方法
测速单 测出来车速是多少
报修单 转派花了几分钟
退款单 钱退到哪去了
会员账户 升银卡时有多少积分
租车单 冻结了多少押金
布展单 最后接的什么电
门店台账 两回盘货隔了多久
预订单 实收定金占几成
对账单 账是哪天对完的
印刷批次 稿件校了几轮
赠券记录 券是从哪个渠道发去的
退货单 买家交了什么凭据
配送单 金额到多少免的运费
入园记录 走的哪种验票方式
保洁单 离上次打扫隔了多久
交接单 哪个部门接收保管了
培训档案 是用什么形式考核的
到访单 在哪里完成的登记
资助申请 谁审批的
缴费单 收了多少会费
借用单 用了几个小时
领料单 用什么单位登记的
签到单 人在哪报的到
发卡单 发的卡是什么颜色
出刊单 终审签字的是谁
活动单 现场安排了多少座位"""


def build(tagged, cross):
    out = []
    base = read(D.parent / "r82/train.json")
    for i, (line, live, f) in enumerate(
        zip(RAW.splitlines(), LIVE.splitlines(), base, strict=True)
    ):
        sys, scope, _, field, _, _ = line.split()
        obj, attr = live.split()
        code = ("AT", "WR", "LZ", "GP")[i % 4] + str(20 + i)
        alt = ("YS", "ME", "VH", "JV")[i % 4] + str(120 + i)
        alias = "竹路枫澄沐月"[i // 8] + "卷松羽莲舟岚河林"[i % 8]
        m = i % 4
        for style in ("s0", "s1", "l0", "l1"):
            static = style[0] == "s"
            time = style[1] == "1"
            t = ["现在", "目前", "按最新信息", "当前"][m] if time else ""
            for k, h in enumerate((*STATES, "swap") if static else STATES):
                for j in (0, 1):
                    # Only the name varies in the pair. The two exposures share the label.
                    id1 = code if j == 0 else alias
                    id2 = alt if j == 0 else "千屿"
                    wrong = h == "swap" or (
                        cross and not static and (i + k + int(time)) % 2 == 0
                    )
                    hid = id2 if wrong else id1
                    label = ["细则", "方案", "办法", "标准"][(i // 4) % 4]
                    business = sys + id1 + label
                    record = sys + scope + obj + id1
                    q = (
                        [
                            f"{business}里，{scope}的{field}{t}怎么定？",
                            f"{t}照{business}，{scope}{field}是啥？",
                            f"{scope}的{field}，{t}看{business}怎么说？",
                            f"想问{business}{t}给{scope}定的{field}。",
                        ][m]
                        if static
                        else [
                            f"{record}{t}{attr}？",
                            f"帮忙翻翻{record}，{t}{attr}？",
                            f"{t}，{record}{attr}？".lstrip("，"),
                            f"我看的是{record}，{t}{attr}？",
                        ][m]
                    )
                    if (i // 4) % 2:
                        if static:
                            q = f"{t}，{business}里{scope}的{field}是怎么说的？".lstrip(
                                "，"
                            )
                        else:
                            q = f"{t}，{record}里{attr}？".lstrip("，")
                    if tagged:
                        q = ("规程：" if static else "业务记录：") + q
                    context = f["valid" if h == "swap" else h].replace(
                        sys, sys + hid + label, 1
                    )
                    assert hid in context and bool(CUE.search(q)) == time
                    y = (
                        ("direct" if h == "valid" else "retrieve")
                        if static
                        else "live_tool"
                    )
                    out.append(
                        dict(
                            q=q,
                            h=context,
                            execution=y,
                            rid=f"aug/{i}/{style}/{h}/{j}",
                            family=f["family"],
                        )
                    )
        for state in ("none", "one", "two"):
            for j in (0, 1):
                x, z = (code, alt) if j == 0 else (alias, "千屿")
                ref = ["那份", "它", "这个", "刚提的那条"][m] + attr + "？"
                one = [
                    f"说的是{sys}{obj}{x}。",
                    f"{sys}只核{obj}{x}就行。",
                    f"我这边有{sys}{obj}{x}。",
                    f"翻到{sys}的{obj}{x}了。",
                ][m]
                two = [
                    f"{sys}{obj}{x}、{z}，我没选。",
                    f"看见{sys}的{obj}{x}和{z}了。",
                    f"{sys}{obj}有两份，{x}或{z}都可能。",
                    f"手边这两条是{sys}{obj}{x}和{z}。",
                ][m]
                if state == "none" and j:
                    ref = "帮我看下，" + ref
                out.append(
                    dict(
                        q=ref,
                        h={"none": "", "one": one, "two": two}[state],
                        execution="live_tool" if state == "one" else "clarify",
                        rid=f"aug/{i}/ref/{state}/{j}",
                        family=f["family"],
                    )
                )
    assert len(out) == 2016
    return out


def pilot():
    old = read(D.parent / "r92/paired.json")["42"]["role_B"]
    n = old["n"]
    d = (old["won"] + old["lost"]) / n
    return dict(families=n, d=d, approx=math.ceil((2.802 / 0.20) ** 2 * d), balanced=80)


def audit(rows):
    result = {}
    for r in rows:
        q, h = clean(r["q"], "scope"), r["h"]
        ids = set(IDENT.findall(q))
        doc = set(IDENT.findall(h))
        flag = "same" if ids & doc else "different" if ids and doc else "other"
        y = r["execution"]
        index = IDENT.search(q)
        pos = "none" if not index else "front" if index.start() < len(q) / 2 else "back"
        cue = "业务记录" if "业务记录" in q else "规程" if "规程" in q else "other"
        for k, v in dict(
            cue=cue,
            length=len(q) // 5,
            position=pos,
            time=int(bool(CUE.search(q))),
            identity=flag,
            source=r.get("source", "fit"),
        ).items():
            result.setdefault(k, {}).setdefault(str(v), Counter())[y] += 1
    return result


def main():
    a = {
        p + "-" + m: build(p == "tagged", m == "cross")
        for p, m in product(("tagged", "natural"), ("same", "cross"))
    }
    old = read(D.parent / "r92/extra.json")
    for rs in a.values():
        assert [(r["rid"], r["execution"], r["family"]) for r in rs] == [
            (r["rid"], r["execution"], r["family"]) for r in old["roles"]
        ]
    write(D / "extra.json", dict(common=old["common"], arms=a))
    write(
        D / "train-audit.json",
        {k: audit(v) for k, v in dict(a, legacy=old["roles"]).items()},
    )
    write(D / "pilot.json", pilot())


if __name__ == "__main__":
    main()
