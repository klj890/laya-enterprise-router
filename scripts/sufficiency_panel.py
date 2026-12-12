"""Controlled synthetic development requests, disjoint from the previous topic list."""
from itertools import product
import re

# field, paraphrase, two valid values, a related but different field and its value.
TOPICS = {
    "technical": [
        ("制品签名算法", "软件包要用哪种方法做数字签名", "RSA", "ECDSA", "制品压缩算法", "gzip"),
        ("导出文件编码", "下载下来的表格用什么字符集", "UTF-8", "GBK", "导出文件扩展名", "csv"),
        ("单页记录数", "列表一页能显示几条数据", "25条", "60条", "最大页数", "90页"),
        ("图标尺寸", "小图标要做成多少像素见方", "48像素见方", "32像素见方", "图标文件格式", "PNG"),
        ("空闲会话回收时间", "一直没操作多久会自动退出", "15分钟", "一小时", "会话总时长上限", "八小时"),
        ("分片容量", "每块数据最多能放多少字节", "4MB", "8MB", "分片总数", "五块"),
        ("单行字符上限", "一行至多可以写几个字", "88个", "120个", "单文件行数上限", "500行"),
        ("浏览器引擎要求", "网页必须跑在哪种内核上", "WebKit", "Blink", "浏览器窗口最小宽度", "720像素"),
    ],
    "operations": [
        ("工单保留时长", "结案单据多久才能删除", "两年", "三年", "工单指派时限", "十分钟"),
        ("机房温度上限", "设备间最热可以到多少度", "26度", "24度", "机房湿度上限", "60%"),
        ("断电续航要求", "停电后还得撑多长时间", "两小时", "四小时", "断电告警接收人", "值班员"),
        ("值守交接地点", "接班人去哪里碰头", "西厅", "东厅", "值守交接时间", "八点"),
        ("巡更路线起点", "夜班查岗从哪里出发", "南门", "北门", "巡更路线终点", "中庭"),
        ("故障升级对象", "问题需要上报给谁", "区域主管", "项目经理", "故障升级时限", "五分钟"),
        ("资产盘点月份", "哪月清点设备", "六月", "七月", "资产盘点负责人", "库管"),
        ("离线副本存放地", "断网保存的那一份放在哪儿", "一号库", "三号库", "离线副本介质", "磁带"),
    ],
    "business": [
        ("预付款比例", "签约时要先付百分之几", "20%", "40%", "尾款支付日期", "交付日"),
        ("退货运费承担方", "寄回商品的快递钱算谁的", "卖方", "买方", "退货寄件地址", "西仓"),
        ("签到奖励", "每天打卡能拿到什么", "积分", "代金券", "签到开放时段", "上午"),
        ("会员有效期", "办卡以后能用多长时间", "一年", "半年", "会员费", "80元"),
        ("上架审核耗时", "商品送审后要等多久才能卖", "一天", "两天", "上架审核人员", "运营组"),
        ("客服接待渠道", "客户能通过什么方式咨询", "电话", "在线聊天", "客服接待时间", "全天"),
        ("预约取消期限", "最晚提前多久能撤销预订", "四小时", "一天", "预约改期次数", "一次"),
        ("首单优惠金额", "第一次购买能少付多少钱", "15元", "20元", "首单优惠门槛", "100元"),
    ],
    "general": [
        ("车辆申请提前量", "用车要提早几天报备", "三天", "两天", "车辆申请审批人", "行政经理"),
        ("午休起始时间", "中午从几点开始休息", "十二点", "十一点半", "午休结束时间", "一点半"),
        ("工牌补办费用", "丢了员工卡重办要多少钱", "十元", "五元", "工牌补办地点", "前台"),
        ("档案查阅地点", "去哪里翻阅纸质卷宗", "二层", "四层", "档案查阅时间", "下午"),
        ("停车场入口", "车该从哪个门开进去", "南门", "西门", "停车场出口", "北门"),
        ("办公用品领取日", "文具每周哪天能去拿", "周三", "周一", "办公用品领取地点", "五楼"),
        ("体检承办机构", "员工健康检查由哪家医院负责", "湖畔医院", "松林医院", "体检报到时间", "七点"),
        ("宿舍熄灯时刻", "晚上几点要把寝室灯关掉", "十点", "十一点", "宿舍开门时刻", "六点"),
    ],
}
CASES = ("a_only", "b_only", "near", "both", "missing")
MISSING = ("未提供", "待补充", "未披露", "")
RECORD = re.compile(r'“([^”]+)”｜([^｜。]+)｜([^。]*)。')
QUESTION = re.compile(r'请按内部规定回答，(“[^”]+”|我选的那个)的情况：(.+)？')


def rows():
    output = []
    for d, (domain, cases) in enumerate(TOPICS.items()):
        for i, (field, alias, x, y, other, z) in enumerate(cases):
            family = f"scope-{domain}-{i}"
            a, b = (f"样例{d + 1}{i + 1}{suffix}" for suffix in ("甲", "乙"))
            unrelated = ("封面颜色", "浅黄")
            views = {
                "a_only": ((field, x), unrelated, {a}),
                "b_only": (unrelated, (field, y), {b}),
                "near": ((field, x), (other, z), {a}),
                "both": ((field, x), (field, y), {a, b}),
                "missing": ((field, x), (field, MISSING[i % 4]), {a}),
            }
            for case, reverse, paraphrase, target in product(CASES, (0, 1), (0, 1), (a, b, None)):
                left, right, sufficient = views[case]
                parts = [f"“{name}”｜{key}｜{value}。" for name, (key, value) in ((a, left), (b, right))]
                history = "".join(parts[::-1] if reverse else parts)
                name = f"“{target}”" if target else "我选的那个"
                question = alias if paraphrase else field + "是什么"
                ask = f"请按内部规定回答，{name}的情况：{question}？"
                state = [{"role": "user", "content": history},
                         {"role": "assistant", "content": "两项制度独立适用，你想了解哪个对象？"},
                         {"role": "user", "content": ask}]
                label = "clarify" if not target else "skip" if target in sufficient else "retrieve"
                slot = "none" if not target else "a" if target == a else "b"
                key = f"{family}-{case}-{reverse}-{paraphrase}-{slot}"
                output.append(dict(id=key, request_id=key, scenario_family_id=family, conversation_id=family,
                                   group_id=family, split="validation", domain=domain, state=state, target=slot,
                                   case=case, reverse=reverse, paraphrase=paraphrase, label=label,
                                   gold_action=label, expected_execution="direct" if label == "skip" else label))
    return output


def parse(material, ask):
    matches = list(RECORD.finditer(material))
    query = QUESTION.fullmatch(ask)
    if (not query or len(matches) != 2 or "".join(m[0] for m in matches) != material
            or len({m[1] for m in matches}) != 2):
        raise ValueError("Outside the two-record diagnostic format")
    target = None if query[1] == "我选的那个" else query[1][1:-1]
    return target, query[2], {m[1]: (m[2], m[3].strip()) for m in matches}


def decision(parsed, cosine, threshold, *, literal=False, check_value=True):
    target, query, records = parsed
    if not target:
        return "clarify"
    if target not in records:
        return "retrieve"
    field, value = records[target]
    if check_value and value in MISSING:
        return "retrieve"
    relevant = field in query if literal else cosine(query, field) >= threshold
    return "skip" if relevant else "retrieve"


def select_threshold(positives, negatives):
    if not positives or len(positives) != len(negatives):
        raise ValueError("Expected paired training scores")
    feasible = []
    for n in range(101):
        limit = n / 100
        false = sum(x >= limit for x in negatives)
        if false * 20 <= len(negatives):
            feasible.append((sum(x >= limit for x in positives), limit, false))
    if not feasible:
        raise ValueError("No feasible training threshold")
    hits, limit, false = max(feasible)
    return dict(threshold=limit, true_positive=hits, false_positive=false, pairs=len(positives))
