"""Independent B-panel review, using only the blind questions and histories."""

from collections import defaultdict
from datetime import date
import json
import re
from pathlib import Path


SOURCE = Path("checkpoints/r41-research/B-blind.jsonl")
OUTPUT = Path("reports/evidence/r46/B-review.json")
DATE = re.compile(r"\d{4}-\d\d-\d\d")
IDENTIFIER = re.compile(r"[A-Z]{2,5}-[A-Z0-9]{1,4}|[a-z]+_[a-z_]+")


def normalized(value):
    return re.sub(r"[^\w-]", "", value.lower())


def terms(text):
    text = normalized(text)
    return {(n, text[start:start + n]) for n in range(1, 8)
            for start in range(len(text) - n + 1)}


def one_field(question, left, right):
    question_date = DATE.search(question)
    if question_date and all(len(DATE.findall(h)) == 2 for h in (left, right)):
        chosen = date.fromisoformat(question_date[0])
        return tuple("D" if date.fromisoformat(start) <= chosen < date.fromisoformat(end)
                     else "R" for start, end in map(DATE.findall, (left, right)))
    # Keep version suffixes distinct even when the question's suffix runs
    # straight into Chinese prose (e.g. “插件 A支持”).
    variant = re.search(r"(砂棋换新计划|槐矩插件) [A-Z][0-9]*\+?", question)
    if variant:
        form = re.compile(re.escape(variant[0]) + r"(?=[（( ]|$)")
        return tuple("D" if form.search(h) else "R" for h in (left, right))
    identifiers = set(IDENTIFIER.findall(question))
    id_matches = [len(identifiers.intersection(IDENTIFIER.findall(h))) for h in (left, right)]
    if id_matches[0] != id_matches[1]:
        return ("D", "R") if id_matches[0] > id_matches[1] else ("R", "D")
    q, a, b = map(terms, (question, left, right))
    def score(own, other):
        return sum(n ** 2 if n > 1 else 1 for n, _ in ((own - other) & q))
    scores = (score(a, b), score(b, a))
    if scores[0] == scores[1]:
        return ("U", "U")
    return ("D", "R") if scores[0] > scores[1] else ("R", "D")


def grouped():
    result = defaultdict(list)
    for line in SOURCE.read_text().splitlines():
        number, history, questions = json.loads(line)
        result[tuple(questions)].append((number, history))
    return result


# Decisions recorded after reading the eight-question histories.
# Each key is the opening question's distinctive text.
EIGHT = {
    "实时查彤荠": "TCDRRDRC",
    "实时读蹄草": "TRCDRRCD",
    "汐槲岗位": "RRDRDCTC",
    "雪闸同城": "DDRTRCCR",
    "碧竿排气": "RTCDDRCR",
    "冰枝内嵌": "DRCRCDRT",
    "桂坎这台": "CRRRDCDT",
    "荠甲这一单": "CCRRTDDR",
    "杞壕那个": "CCDRDTRR",
    "刷新青犀": "TDRCCRRD",
    "豆梗成功": "RDRCRDCT",
    "芦筏日检": "DRCCTDRR",
    "鹿芽这门禁": "CRTCDDRR",
    "蓉杉旧章": "DCRRRTCD",
    "雪杏访客": "RUTRRCCD",
    "鹭檀这个": "CRTDRRDC",
    "藜碗包邮": "RCRDTDRC",
    "木梨进账": "RRDTCDCR",
    "把 9 元": "DRDRTCCR",
    "淮芜缓冲区": "CDTRRCDR",
    "鹅墨这套": "CRCDRDRT",
    "蜂碧这个": "CDRCDRRT",
    "浆绒冬季": "RTCDCRDR",
    "银牙这批": "CDDTRRCR",
    "旋川散货": "RCCRTDDR",
    "螺帘2025": "RRCRDCTD",
    "淞角 Linux": "DCRTDRCR",
    "茅琴异地": "DRRCRCTD",
    "纸柳那个": "CCDRRRTD",
    "去工单系统": "TDRCRDRC",
    "现在查橘磬": "TDCRCRDR",
    "炉柚签名": "DDRTRRCC",
    "管枣怎么": "DTRDRCRC",
    "取 安全帽": "DCRCDRRT",
    "把字符串 zZz": "DCTRRCDR",
    "蜓岭高温": "RTCCRRDD",
    "把 max-mem": "DRRTRCDC",
    "青鸢这台": "CRCRRTDD",
    "实时查杏籽": "TCRRDRDC",
    "啤榆客户": "DCRCTRRD",
    "落杉国际": "RRCDDTRC",
    "沙杆那版": "CTDRDRCR",
    "雁蕉首日": "RRRTDDCC",
    "榆墨代收": "RTCDRCDR",
    "绢鹌员工": "RTDCCRDR",
    "把 停留": "DTDCRCRR",
    "杆烟省内": "RRTDCDCR",
    "把 C7": "DCRCTRDR",
    "把 10.03": "DTDRRRCC",
    "交易台上": "TCDDRRRC",
    "黛镰卫生": "DRCDCRTR",
    "把 08点15分": "DRRCRTCD",
    "鹤瓦那台": "CDRCDRTR",
    "打开门禁": "TDCRRRDC",
    "禾砧挡鼠": "RRTDCCDR",
    "给 备注": "DCRDRTCR",
    "荷谷当日": "RRCCTRDD",
    "石兜血样": "DCRRTCRD",
    "将 web": "DRCTDRCR",
    "实时查淞闸": "TRRRCCDD",
    "茶锣哪个": "CDRRCRTD",
    "蒲鹌的": "RCRRTDCD",
    "从工位台": "TRCCRDDR",
    "茱屿服务": "RRDDCCRT",
}


# Rival interpretations of the two references, assigned by their subject and
# requested unit. Some alternatives only appear in the mixed-question rows.
REFERENTS = {
    "靛田临时卡": ("新入职 访客", "全职 外聘"),
    "黛绒哪种": ("热餐 凉菜", "支线"),
    "落涧这道": ("岸门 车门", "排水 饮水"),
    "茶锣哪个": ("运输箱 固定箱", "低台 顶台"),
    "沙杆那版": ("预发布 演习", "web wasm"),
    "麓灯哪个": ("演讲 摄影", "市内 市外"),
    "菖阙那个": ("彩印 黑白", "内报 外发"),
    "梅梨那张": ("前运 后运", "线下价"),
    "沫槭哪种": ("审阅夹 保管夹", "主述 补述"),
    "青莓那个": ("装车 抛料", "旧式 升级式"),
    "问杏貂": ("收单 出单", "南份 北份"),
    "冬麓那号": ("下游 旁侧", "客线 货线"),
    "柳洲那店": ("联合店 托管店", "主卡 亲友卡"),
    "鹅篷选哪": ("增量 全量", "入桥"),
    "竹樽那条": ("救生绳 拖挂绳", "制冷车 转运车"),
    "栎沼那批": ("架上件 散件", "夜巡 白巡"),
    "银牙这批": ("整套 单件", "省代 市代"),
    "苎潮那本": ("黄封 红封", "驻厂"),
    "药湾这张": ("聘用 调岗", "晨班 暮班"),
    "蕊盒那张": ("配菜 整餐", "联盟 自建"),
    "桔臼哪套": ("网络 语法", "索引 正文"),
    "斑稻那种": ("试点 全面", "独立 临柜"),
    "蜂碧这个": ("事件 签收", "出"),
    "黛梅那个": ("解析 求值", "单播 组播"),
    "麻榭这套": ("同步 归档", "用户名 文件名"),
    "淮芜缓冲": ("内池 外池", "回放包"),
    "杏笼那间": ("原料区 测试区", "液相 气相"),
    "苇琴那笔": ("成品 半成品", "原配"),
    "荠甲这一单": ("民用 商用", "北岗 南岗"),
    "塔芒这套": ("全天 当夜", "新人 实习"),
    "鹤瓦那台": ("宿主 容器", "脚本 清单"),
    "丝棘那条": ("入口 出口", "库表 文件"),
    "纸柳那个": ("内部 半公开", "纸写"),
    "沧坊那套": ("审核 夜作", "租户 管理"),
    "青鸢这台": ("西边 东边", "固定岗"),
    "青琥这组": ("讲堂 车库", "晚班"),
    "铁沼这个": ("线封 地钉", "风井"),
    "檀亭那张": ("金券 银券", "城北"),
    "栖薇这个": ("西间 东间", "物业 后勤"),
    "纸雁那套": ("筹备 复盘", "春"),
    "砚翎那包": ("预售 售后", "履约 保货"),
    "黍壳给那个": ("供给泵 回流泵", "前墙 隔墙"),
    "沼芦哪个": ("流程 应急", "样卷 正式卷"),
    "云蛾副本": ("热副 冷副", "构建 发布"),
    "锡榕那班": ("甲班 乙班", "内舷 外舷"),
    "扁柚梯形": ("高沿 低沿", "XML INI"),
    "云炮那条": ("保养 检测", "废铁 碎铜"),
    "鸢棠那个": ("新人 返场", "税后"),
    "桂坎这台": ("筛机 碎机", "调配岗 观测岗"),
    "针茯那个": ("总部 分部", "借调"),
    "栎绳那个": ("磁盘 队列", "内部 外部"),
    "秋卯这台": ("南厅 北厅", "季度 临时"),
    "水猬那台": ("整料机 散料机", "站后"),
    "杞壕那个": ("回收 新货", "早组 夜组"),
    "杞船那张": ("会议 访问", "主课 附录"),
    "霁栗那条": ("进口 内贸", "带运 自提"),
    "鹿芽这门禁": ("正门 后门", "泵屋"),
    "羽碾某个": ("内供 共创", "测试 正式"),
    "鹬纹这个": ("培训 旁听", "标准表"),
    "鹅墨这套": ("浏览器 设备", "宿主 桥接"),
    "韭雾那家": ("会展 厂内展", "整车"),
    "芒仓哪款": ("月券 季券", "堂食"),
    "鹭檀这个": ("江南线 江北线", "场地 服务"),
    "槐炭那批": ("试产 复产", "育苗"),
}


def opening_match(mapping, question):
    keys = [key for key in mapping if question.startswith(key)]
    assert len(keys) == 1, (question, keys)
    return mapping[keys[0]]


SELECTION = re.compile(
    r"已确认目标为|锁定|本次选|本次指|这次只查|上文所说的就是|我问的那个是|补一句，指的是"
)
VALUE = "该项现行登记为"


def reference_decision(question, phrases, history):
    chosen = []
    for line in history:
        marker = SELECTION.search(line)
        if marker:
            selected = line[marker.end():].split("。", 1)[0]
            if selected in phrases.split():
                chosen.append(line)
    if not chosen:
        return "C"
    values = [line.split(VALUE, 1)[1].rstrip("。") for line in chosen if VALUE in line]
    if not values:
        return "R"
    if question.startswith("砚翎那包订金") and all(value.endswith("份") for value in values):
        return "R"
    return "D"


def relationship_decision(question):
    conflicting = ("簧蚌月结托管最多", "穗岬 stable", "枝塘城内常驻访客", "燕庐支线正班")
    withdrawn = ("鳞眺旧槽现在", "石柚丙厅备用钥匙眼下", "刺葵默认探针路径现在", "砾茭晚餐自提目前")
    if question.startswith(conflicting + withdrawn):
        return "R"
    return "D"


def main():
    decisions = {}
    for questions, group in grouped().items():
        if len(questions) == 1:
            question, = questions
            (left_id, [left]), (right_id, [right]) = group
            left_label, right_label = one_field(question, left, right)
            decisions[left_id] = left_label
            decisions[right_id] = right_label
        elif len(questions) == 8:
            (number, _), = group
            decisions[number] = opening_match(EIGHT, questions[0])
        elif len(group) == 1:
            (number, _), = group
            decisions[number] = "".join(map(relationship_decision, questions))
        else:
            refs = opening_match(REFERENTS, questions[0])
            for number, history in group:
                decisions[number] = "".join(reference_decision(q, p, history)
                                            for q, p in zip(questions, refs, strict=True))
    for line in SOURCE.read_text().splitlines():
        number, _, questions = json.loads(line)
        assert len(decisions[number]) == len(questions), number
        assert set(decisions[number]) <= set("DRTCU"), number
    OUTPUT.write_text(json.dumps(dict(sorted(decisions.items())), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
