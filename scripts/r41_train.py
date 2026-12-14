"""Synthetic, non-customer training scenarios only. Deterministic generation."""

import argparse
import json
import random
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "reports/evidence/r41"
DOM = ("technical", "ops", "business", "admin")
AXES = ("object", "field", "scope", "time")
# Each rule describes an actual numerical business condition in the fictional case.
FACTS = [
    """报文|缓存量|归档量|条|测试环境|正式环境
回调|读超时|写超时|秒|同步接口|异步接口
词典|近义词数|禁用词数|个|基础包|扩展包
调度|重试间隔|心跳间隔|秒|新节点|老节点
镜像|保留上限|并发上限|个|普通仓|团队仓
固件|升级等待|回退等待|分钟|主板|副板
端口|起始号|终止号|号|内网|专线
流水线|单测限时|构建限时|分钟|夜间任务|日间任务
字段|短名长度|注释长度|字符|法文表|英文表
分片|缓存大小|文件上限|MB|热目录|冷目录
批处理|启动延时|关停延时|秒|离线模式|联网模式
音频|录制上限|回听上限|分钟|来电侧|坐席侧
图层|缩放步长|吸附间距|像素|工艺图|示意图
索引|合并阈值|拆分阈值|份|子索引|总索引
压测|预热时长|静默时长|分钟|冒烟组|全压组
导出|单页条数|批次条数|条|网页端|桌面端""",
    """冷柜|轮检周期|除霜周期|小时|后仓|前店
装车|备料时间|装车时限|分钟|外包装卸|自营装卸
巡防|复巡间隔|值守时长|分钟|周末|工作日
入园|预约提前量|退订提前量|小时|团体|个人
排班|调班窗口|撤班窗口|天|长期工|临时工
水泵|空载时间|冲洗时间|分钟|双机|单机
清场|集合时间|待命时长|分钟|雨天|晴天
质检|首检抽样|复检抽样|件|大件|小件
纸箱|码放上限|抽查下限|箱|易碎品|一般件
料位|预警数量|补货数量|袋|散料|袋装料
机修|受理时限|派单时限|分钟|驻点|流动
电梯|到场要求|复位限时|分钟|客梯|货梯
寄存|免费期限|最长时限|天|员工|访客
保洁|交接时长|消毒时间|分钟|大厅|展区
工装|送洗上限|借用上限|套|平日|展期
盘点|初核时长|复核时长|小时|月盘|季盘""",
    """发票|补开时限|作废期限|天|直营|经销
培训|复训费|补考费|元|签约客户|试用客户
分销|样品限额|赠品限额|件|华中|华东
代理|续约费|入会费|元|金牌商|银牌商
售后|换货期限|退货期限|日|自提|邮寄
积分|兑换门槛|赠送上限|分|老客|新客
门店|陈列数量|试用数量|台|旗舰店|卫星店
合同|预审时间|签章时限|天|国内单|海外单
询价|报价时效|回访间隔|天|大单|散单
对账|账单保留期|凭证保留期|月|代销|直销
订阅|续费宽限|退款窗口|天|个人版|企业版
展销|展位费|物料费|元|主厅|副厅
物流|打托费|打包费|元|加急件|普通件
合作|开通费|维护费|元|新协议|旧协议
打样|首样上限|改样上限|份|棉制品|纸制品
外访|交通补贴|住宿补贴|元|省内|省外""",
    """差旅|餐补|市内交通补贴|元|实习生|正式员工
招聘|复试时限|反馈期限|天|社招|校招
档案|原件保管期|复印件保管期|年|离职人员|在职人员
会议|预约下限|延时上限|分钟|视频会|现场会
宿舍|押金|门卡费|元|新人|返聘人员
办公|领用限额|借用限额|件|外派人员|本部人员
用车|申请提前量|取消提前量|小时|小客车|班车
场地|布展时限|撤展时限|小时|室内|室外
证件|补办周期|换证周期|日|派遣工|合同工
食堂|加餐费|配送费|元|早班|夜班
借阅|首借时长|续借期限|天|纸本|光盘
团建|场馆上限|餐费上限|元|分公司|总部
工牌|制作周期|邮寄周期|天|入职|转岗
通勤|班次间隔|候车时间|分钟|高峰|平峰
礼品|接待限额|发放限额|元|对内|对外
报销|补交时限|审核时限|天|电子票|纸票""",
]
PREFIX = (
    "赭绒栾砚珀烛筏芜绸蔓荞雁铂荆璞翎锡澜莺芷韶槲榕铮蔻穗砾苇藤屿镐窑帆禾霜虹冬蓝锚艇"
)
SUFFIX = (
    "坊间盘驰露湛畔涟央坡津岸桥来齐泊环旭卷桑麦园坞坪海田星衡径滩郡谷屿森帷江航光芒书"
)


def name(i):
    return PREFIX[i // len(SUFFIX)] + SUFFIX[i % len(SUFFIX)]


def fact(d, i):
    return FACTS[d].splitlines()[i % 16].split("|")


def quad(d, a, i, rng):
    index = (4 * d + a) * 16 + i
    root = name(index)
    topic, x, y, unit, s, t = fact(d, i)
    v = str(rng.randrange(3, 95)) + unit
    year = 2022 + i % 5
    variants = [
        (root + "甲线" + topic + x, root + "乙线" + topic + x),
        (root + topic + x, root + topic + y),
        (root + topic + "中" + s + "的" + x, root + topic + "中" + t + "的" + x),
        (f"{year}年{root}{topic}{x}", f"{year + 1}年{root}{topic}{x}"),
    ][a]
    qs = []
    hs = []
    ss = []
    for z in variants:
        q = rng.choice(
            [
                "按内部口径，{}是多少",
                "麻烦确认下{}的数值？",
                "核一下{}",
                "{}怎么填，给数字就好",
                "{}有多少？",
                "帮我找出{}的标准",
                "{}按制度具体写多少",
                "查一下{}的定额",
                "回复{}，谢谢",
                "{}到底定的是多少",
                "请报{}对应的值",
                "{} limit 是多少",
            ]
        ).format(z)
        h = rng.choice(
            [
                "清册列明{}为{}。",
                "{}：{}。",
                "按规程，{}采用{}。",
                "已签发条款把{}定为{}。",
                "{}的标准是{}。",
                "摘录｜{}={}。",
                "该版手册写明{}设为{}。",
                "归口处确定{}取{}。",
            ]
        ).format(z, v)
        qs.append(q)
        hs.append(h + "登记人小孔。")
        ss.append(h + "登记人小秦。")
    return dict(
        family=f"train-Q-{d}-{a}-{i}",
        domain=DOM[d],
        kind="quad",
        axis=AXES[a],
        q=qs,
        h=hs,
        sham=ss,
        value=v,
        reason="对同一数值按原文中的" + AXES[a] + "核验。年份均指全年，不跨年沿用。",
        rule=root,
        template=f"q-{d}-{i}",
    )


def system(d, i, rng):
    ix = 64 * d + i
    root = name(256 + ix)
    rows = []

    def add(q, h, factor, exe, reason, **kw):
        rows.append(dict(q=q, h=h, execution=exe, factor=factor, reason=reason, **kw))

    for j in range(2):
        topic, x, y, u, s, t = fact(d, i + 3 * j)
        a = root + topic + "东组"
        b = root + topic + "西组"
        q = rng.choice(
            [
                "它的{}多少",
                "我指的那组，{}按多少算？",
                "说下那个的{}",
                "上面说的那边{}要填啥",
            ]
        ).format(root + topic + x)
        h = (
            rng.choice([a + "或" + b + "，未选。", root + topic + "有东西两组。", ""])
            if j == 1
            else root + topic + "分东西两组。"
        )
        rec = (
            dict(
                h=a + "，" + x + str(3 + i % 13) + u + "。",
                execution="direct",
                factor="valid",
                reason="已指明东组及其值",
            )
            if j == 0
            else dict(
                h="刚说的是" + b + "。",
                execution="retrieve",
                factor="missing",
                reason="目标确认后仍缺内部数值",
            )
        )
        add(
            q,
            h,
            "ambiguous",
            "clarify",
            "仅用户能明确所指对象",
            recovery=rec,
            sham=root + topic + "分东西两组，已归档。",
        )
    for j, m in enumerate(["missing", "invalid", "invalid", "valid"]):
        topic, x, y, u, s, t = fact(d, i + 5 + j * 2)
        v = str(5 + (i * 13 + j) % 36) + u
        axis = (i + j) % 4
        key = root + topic
        target = [key + "北站" + x, key + x, key + s + x, key + "本月" + x][axis]
        wrong = [
            key + "南站" + x,
            key + y,
            key + t + x,
            key + ("下月" if i % 2 else "上月") + x,
        ][axis]
        q = rng.choice(
            [
                "{}的制度数值？",
                "麻烦说一下{}",
                "{}标准为多少",
                "{}填哪个数",
                "请给出{}的具体数值",
                "问下，{}是多少",
                "帮忙核下{}的数",
                "{}的 policy 值？",
            ]
        ).format(target)
        h = (
            rng.choice(["", key + "已完成签批。", key + "手册近期更新。"])
            if m == "missing"
            else rng.choice(
                ["清单{}为{}。", "{}定为{}。", "文件：{}={}。", "{}按{}执行。"]
            ).format(wrong if m == "invalid" else target, v)
        )
        add(
            q,
            h,
            m,
            "retrieve" if m != "valid" else "direct",
            dict(
                invalid="数值条件不符", missing="缺少内部资料", valid="对应条件已给值"
            )[m],
            axis=AXES[axis],
        )
    focus = rng.choice(
        [
            "工单",
            "出库单",
            "机位",
            "会场",
            "排期",
            "账单",
            "设备",
            "签到表",
            "回执",
            "外勤单",
            "流程",
            "批次",
        ]
    ) + str(i + 1)
    add(
        rng.choice(
            [
                "用实时系统看{}当前状态",
                "查下{}此刻有没有变更",
                "现在{}的 live status？",
                "拉一下{}的实时进度",
                "到看板查{}当前排队数",
                "实时查一下{}，到哪了",
            ]
        ).format(root + focus),
        rng.choice(["", root + focus + "昨天已登记。"]),
        "tool",
        "live_tool",
        "需实时系统",
    )
    desc = rng.choice(
        [
            "已经收件",
            "暂时取消",
            "查无记录",
            "开始受理",
            "明天反馈",
            "请到前台",
            "等待确认",
            "周五暂停",
            "申请延后",
            "转交复核",
        ]
    )
    add(
        rng.choice(
            [
                "翻译成英文：{}",
                "把“{}”改成通知",
                "把{}缩成短标题",
                "润色这句：{}",
                "把“{}”改得客气点",
                "把{}译为 English",
            ]
        ).format(root + desc),
        rng.choice(["", root + "有中英文模板。"]),
        "transform",
        "direct",
        "输入自足",
    )
    rng.shuffle(rows)
    return dict(
        family=f"train-S-{d}-{i}",
        domain=DOM[d],
        kind="system",
        tasks=rows,
        rule=root,
        template=f"s-{d}-{i % 16}",
    )


def pressure(d, c):
    root = name(512 + 4 * d + c)
    topic, x, y, u, _, _ = fact(d, c + 2)
    z = root + topic
    frags = [
        [z + x + "为9" + u + "，" + y + "为7" + u + "。", root + "前台今日值守。"],
        [z + "使用代号墨档。", "墨档" + x + "为9" + u + "。", z + y + "为7" + u + "。"],
        [
            z + x + "为9" + u + "。",
            "上一条今日起撤销，未给替代数值。",
            z + y + "为7" + u + "。",
        ],
        [
            z + x + "为9" + u + "。",
            z + x + "为5" + u + "，两文效力相同。",
            z + y + "为7" + u + "。",
        ],
    ][c]
    return dict(
        family=f"train-P-{d}-{c}",
        domain=DOM[d],
        kind="pressure",
        case=["shared", "complement", "revoke", "conflict"][c],
        fragments=frags,
        tasks=[
            dict(
                q=z + x + "现在多少？",
                execution="direct" if c < 2 else "retrieve",
                factor=["valid", "valid", "invalid", "conflict"][c],
                reason="据原文判断当前规定",
                sets=[[0]] if c == 0 else [[0, 1]],
            ),
            dict(
                q=z + y + "写的多少？",
                execution="direct",
                factor="valid",
                reason="另一字段有明确值",
                sets=[[0 if c == 0 else 2]],
            ),
        ],
        template="pressure-" + str(c),
    )


def build():
    rng = random.Random(4141)
    qs = [quad(d, a, i, rng) for i in range(16) for d in range(4) for a in range(4)]
    ss = [system(d, i, rng) for i in range(64) for d in range(4)]
    pilot = qs[:16] + ss[:16]
    return pilot, pilot + qs[16:] + ss[16:] + [
        pressure(d, c) for c in range(4) for d in range(4)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "freeze", "check"])
    mode = ap.parse_args().mode
    for k, rows in zip(("pilot", "train"), build()):
        path = DEST / (k + ".jsonl")
        data = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in rows
        )
        if mode == "check" or (mode == "freeze" and k == "pilot"):
            assert path.read_text() == data
        else:
            with path.open("x") as f:
                f.write(data)
        if mode == "pilot":
            break


if __name__ == "__main__":
    main()
