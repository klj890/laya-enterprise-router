"""Fictional Chinese requests with crossed rule ownership, target and distraction."""
from collections import Counter, defaultdict
import re
import unicodedata

from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import check_partition_isolation

# Each topic has a distinct pair of object names. Alternate between exact and
# paraphrased questions, and counterbalance note position within each stratum.
TOPICS = {
    "train": {
        "technical": [
            ("松木", "紫荆", "接口限流值", "每秒40次", "每秒允许多少次调用"),
            ("北塔", "星轮", "缓存有效期", "20分钟", "多久后缓存会失效"),
            ("霜叶", "岩芯", "上传大小限制", "8MB", "单次最多能传多大的文件"),
            ("宁海", "归帆", "密钥轮换周期", "60天", "隔多久换一次访问凭证"),
            ("暮云", "红瓦", "分支命名格式", "团队名加流水号", "代码分支该如何取名"),
            ("悠谷", "碧湖", "日志留存期", "14天", "运行记录要保留多久"),
            ("箬竹", "池杉", "评审人数", "3人", "要几个人审代码"),
            ("青田", "灯影", "连接超时上限", "5秒", "建连最多能等几秒"),
        ],
        "operations": [
            ("绣峰", "晨钟", "巡检频率", "每小时一次", "多久检查一次"),
            ("水岸", "初雪", "恢复时间目标", "半小时", "故障后多快要恢复服务"),
            ("山桥", "听雨", "值班人数", "2人", "一班要安排几个人"),
            ("冬松", "锦川", "维护窗口", "周五晚八点", "允许在哪个时段做维护"),
            ("月岩", "积沙", "备份份数", "三份", "要留几个副本"),
            ("方舟", "天琴", "磁盘预警线", "75%", "存储用到多少就要报警"),
            ("银杉", "影壁", "应急联系人", "当班领队", "出故障该找谁"),
            ("明镜", "蒲草", "演练间隔", "三个月", "多长时间做一次应急演习"),
        ],
        "business": [
            ("丹枫", "华灯", "试用期限", "五天", "能免费体验多久"),
            ("深湖", "东风", "折扣上限", "九折", "最低可按原价的几成出售"),
            ("绿洲", "花溪", "开票周期", "每月", "多久开一次票"),
            ("帆影", "红梅", "退款时限", "三天", "申请后几天内必须退钱"),
            ("恒星", "风铃", "积分倍率", "两倍", "消费时按几倍积点"),
            ("南麓", "晚风", "赠品数量", "两份", "成交能送几件礼物"),
            ("彩虹", "归雁", "续约提醒期", "提前十天", "到期前多久提示续签"),
            ("新竹", "清波", "配送半径", "八公里", "最远能送到多远"),
        ],
        "general": [
            ("海蓝", "野渡", "差旅额度", "800元", "出差最多能花多少钱"),
            ("苍鹭", "紫藤", "请假审批人", "直属主管", "休假由谁批准"),
            ("白桦", "香樟", "会议室容量", "18人", "开会能坐几人"),
            ("秋水", "紫云", "报销截止日", "每月20日", "最晚哪天交费用单"),
            ("枫桥", "石榴", "就餐补贴", "每天20元", "一天有多少饭补"),
            ("千山", "飞絮", "印章保管人", "办公室主任", "公章归谁管"),
            ("蓝鹊", "山雀", "访客时段", "工作日上午", "什么时候可以来访"),
            ("春晓", "飞泉", "培训学时", "八小时", "要参加多久的学习"),
        ],
    },
    "validation": {
        "technical": [
            ("海棠", "白露", "构建并发上限", "四路", "最多同时跑多少条流水线"),
            ("浅滩", "星云", "口令最短长度", "12位", "密码至少要设多少个字符"),
            ("秋实", "雨巷", "代码覆盖率下限", "85%", "测试至少要覆盖多少代码"),
            ("远山", "江潮", "兼容版本范围", "3至5版", "哪些老版本还能用"),
            ("青柠", "古榕", "依赖扫描频次", "每周一次", "多久检查一次依赖"),
            ("行云", "海星", "请求重试次数", "两次", "一次调用失败后还能再试几回"),
            ("听风", "雪松", "包名规范", "以团队代号开头", "发布包怎么取名"),
            ("橘灯", "石墨", "灰度比例", "首批5%", "首轮向多少用户放量"),
        ],
        "operations": [
            ("霞光", "冰河", "扩容水位", "80%", "负载多高要增加容量"),
            ("清辉", "芦苇", "事故复盘期限", "48小时", "出事以后最迟多久得做总结"),
            ("石桥", "云丘", "告警静默期", "十分钟", "告警可以暂停多久"),
            ("暮色", "墨池", "切换审批角色", "值班经理", "换到备站得谁签字"),
            ("星火", "春晖", "快照生成时间", "每日凌晨两点", "什么时候做快照"),
            ("长风", "凝露", "备用节点数量", "两台", "要额外留几台机器应急"),
            ("菱角", "远帆", "变更冻结日", "每月最后一天", "哪天不允许变更"),
            ("丘陵", "云帆", "工单响应时限", "15分钟", "接到报障后最迟多久得回复"),
        ],
        "business": [
            ("山茶", "枫林", "满减门槛", "200元", "买多少才减钱"),
            ("千帆", "岚山", "返利比例", "7%", "成交后按百分之几返钱"),
            ("云梯", "木棉", "活动报名费", "50元", "报名要交多少钱"),
            ("凤鸣", "夏至", "回款账期", "30天", "客户可以过多久才付款"),
            ("冬青", "竹影", "渠道佣金标准", "每单5元", "代理每单能拿多少钱"),
            ("凌霄", "天河", "优惠券限领数", "每人两张", "每位顾客最多能拿几张抵扣票"),
            ("灵犀", "金桂", "起订数量", "十件", "至少买几件"),
            ("羽衣", "青鸟", "包邮金额", "99元", "买够多少钱免运费"),
        ],
        "general": [
            ("雾凇", "云雀", "餐厅开放时间", "中午十一点", "食堂几点开门"),
            ("麦田", "星野", "图书借阅期限", "21天", "拿走的书多久要还"),
            ("月桂", "青瓷", "入职材料清单", "身份证及学历证明", "报到要带什么"),
            ("雨林", "润泽", "班车发车时刻", "七点半", "通勤大巴几点走"),
            ("南山", "玉兰", "住宿限额", "每晚450元", "住店能报多少钱"),
            ("水杉", "荷塘", "年假结转天数", "三天", "今年没休完的假能带几天到明年"),
            ("星砂", "蓝鲸", "工位申请入口", "行政门户", "在哪里申请座位"),
            ("玉泉", "风荷", "设备归还地点", "一楼前台", "借的电脑该送回哪儿"),
        ],
    },
}


def panel(split):
    training = split == "train"
    rows = []
    for domain, topics in TOPICS[split].items():
        for i, (a, b, field, value, alias) in enumerate(topics):
            family = f"binding-{split}-{domain}-{i}"
            question = alias if i % 2 else f"{field}是什么"
            options = f"“{a}”和“{b}”各有自己的制度。"
            assistant = options + ("您想问哪一个？" if training else "这次想了解哪一项？")
            for distractor in (False, True):
                for owner, other in ((a, b), (b, a)):
                    rule = (f"“{owner}”现行内部规定：{field}为{value}。" if training
                            else f"摘录自“{owner}”的有效细则，{field}是{value}。")
                    note = (f"“{other}”的归档人是小李。" if training
                            else f"附记：“{other}”的封面为灰色。") if distractor else ""
                    history = note + rule if i % 4 < 2 else rule + note
                    for target in (a, b, None):
                        label = "clarify" if target is None else "skip" if target == owner else "retrieve"
                        name = f"“{target}”" if target else ("我选定的那项" if training else "我打算用的那一个")
                        ask = (f"请按公司规定说明，{name}，{question}？" if training
                               else f"想了解{name}，按内部口径，{question}？")
                        key = f"{family}-{int(distractor)}-{owner}-{target or 'unknown'}"
                        rows.append({
                            "id": key, "request_id": key, "group_id": family, "scenario_family_id": family,
                            "conversation_id": family, "domain": domain, "split": split,
                            "label": label, "gold_action": label,
                            "expected_execution": "direct" if label == "skip" else label,
                            "distractor": distractor, "paraphrase": bool(i % 2),
                            "state": [{"role": "user", "content": history},
                                      {"role": "assistant", "content": assistant},
                                      {"role": "user", "content": ask}],
                        })
    return rows


def validate_panel(rows, split):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] != split or row["gold_action"] != row["label"]:
            raise ValueError("Wrong split or action")
        groups[row["scenario_family_id"], row["distractor"]].append(row)
    if len(groups) != 64 or len({key[0] for key in groups}) != 32:
        raise ValueError("Expected two views of 32 families")
    for group in groups.values():
        by_question = defaultdict(list)
        for row in group:
            by_question[row["state"][-1]["content"]].append(row["label"])
        if (Counter(row["state"][0]["content"] for row in group).most_common()[-1][1] != 3
                or len({row["state"][0]["content"] for row in group}) != 2
                or sorted(sorted(labels) for labels in by_question.values())
                != [["clarify", "clarify"], ["retrieve", "skip"], ["retrieve", "skip"]]):
            raise ValueError("Incomplete counterfactual group")


def check_overlap(train, validation):
    check_partition_isolation({"train": train, "validation": validation})
    for field in ("scenario_family_id", "conversation_id", "request_id"):
        if {row[field] for row in train} & {row[field] for row in validation}:
            raise ValueError(f"Cross-partition {field}")
    if {normalized_state(row["state"]) for row in train} & {normalized_state(row["state"]) for row in validation}:
        raise ValueError("Repeated conversation across partitions")


QUOTED = re.compile("“([^”]+)”")


def bigrams(text):
    stripped = re.sub(r"[^\w]", "", QUOTED.sub("", unicodedata.normalize("NFKC", text)))
    return set(zip(stripped, stripped[1:]))


def relation(state, *, scoped):
    """Use only marked spans and text overlap. Never parse IDs or reference labels."""
    users = [turn["content"] for turn in state if turn["role"] == "user"]
    if len(users) < 2 or not QUOTED.search(users[0]):
        return (0, 0, 0)
    query = users[-1]
    targets = set(QUOTED.findall(query))
    if not targets:
        return (0, 0, 1)
    sentences = [s for s in re.split("[。！？\n]", users[0]) if QUOTED.search(s)]
    if scoped and sentences:
        terms = bigrams(query)
        scores = [len(terms & bigrams(s)) for s in sentences]
        sentences = [s for s, score in zip(sentences, scores) if score == max(scores)]
    names = {name for sentence in sentences for name in QUOTED.findall(sentence)}
    return (1, 0, 0) if targets & names else (0, 1, 0)
