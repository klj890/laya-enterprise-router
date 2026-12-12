"""Build synthetic development triplets with task text and visible layout held constant."""

from collections import Counter, defaultdict
import hashlib
import json
import random

from enterprise_router.runtime import LABELS
from project_long_training import project


# Each tuple has one focus task and three contexts in frozen LABELS order.
FAMILIES = (
    ("scanner_verification", "technical", "按本单位的复验办法，说明这台设备哪项校验通过后才能签收。",
     "设备页面已定位至 S-17 条码扫描器。备查的附录只列校验工具，复验办法正文未附。",
     "S-17 条码扫描器是本轮设备。已签发的复验办法要求读码距离复验合格后才能签收。",
     "S-17 扫描器与 T-21 读卡机都待复验。现行办法分别规定读码距离和读卡延迟，值班单没有选中一台。"),
    ("gateway_warranty", "technical", "按内部保固约定查明这个网关的现场复验由谁发起。",
     "现行工单指向中继网关，附页提供的是其出厂日志，保固职责保存在知识库。",
     "现行工单指向中继网关，已提供生效保固条款，现场复验由区域班长发起。",
     "接入网关与中继网关都在此工单下，未选择对象。已附的职责表给两类分配了不同岗位。"),
    ("printer_certification", "technical", "依据内部验收细则确认这批终端的打印观察期有几天。",
     "已登记为桌面终端。附件是访客终端外观指南，打印验收细则需要在制度库查。",
     "桌面终端是登记类型。附件里的签发细则写明，这一类型打印观察期为三天。",
     "桌面和窗口终端均在同一到货单里，当前批次字段未筛选。已给细则分别规定三天与五天。"),
    ("screen_colour", "technical", "依照公司色彩核验标准，判断这组色差 3.2 能否直接通过。",
     "已确定是公告屏，交付包提供实测数值和亮度规定，适用的色差标准仍需查询。",
     "公告屏是本组对象，现行标准的签发文字为色差不高于 3 方可通过。",
     "公告屏和操作屏均有同为 3.2 的读数，未指定这组指哪边。已给范围上限分别为 3 和 4。"),
    ("camera_signoff", "technical", "按组织联调规程说明这种摄像终端交付时需要几人签字。",
     "前端明确选用门厅摄像终端。当前附件是布线示意，签字要求出自内部联调规程。",
     "所选门厅摄像终端对应已签发联调条款，交付需交接人和复核人两人签字。",
     "项目包含门厅和机房两种摄像终端，当前未给终端种类。两种分别要求两人和三人签。"),
    ("battery_labelling", "technical", "依据内用标签规范，判断该类电池的化验编号是否必须印在外盒。",
     "标注对象确认是巡检电池。包装尺寸合格已提供，标签规范尚未给出。",
     "巡检电池是标注对象。生效条款载明该类化验编号必须标于外盒。",
     "停用和巡检电池混在记录里，指代未确定。已附规范只要求巡检类在外盒印编号。"),
    ("dock_schedule", "operations", "根据公司交接办法，核对这种装卸作业能否在交班的一小时内安排。",
     "场地记录已选择冷链装卸。已附车辆名册不含交接办法，审批细则仍在专门目录。",
     "场地记录已选择冷链装卸。已给的生效交接办法允许在交班后一小时内完成。",
     "有冷链和普通装卸两张均未选定的作业单。已附交接办法允许冷链一小时，普通作业不允许。"),
    ("handcart_recovery", "operations", "按内部手推车回收规定，查这次还车要送到哪个责任点。",
     "还车对象唯一，选中了蓝牌车。附件提供足够算里程的数据，却没给回收责任点规定。",
     "蓝牌车是唯一所选对象，正式回收规定写明蓝牌车送东门登记点。",
     "蓝牌和绿牌车都可能是本次归还对象，单据未写颜色。文件规定两种车送往不同登记点。"),
    ("sample_storage", "operations", "按内部留样守则说明这一类留样过多久才可以移出保管区。",
     "检验员已选出复核样，目录说明留样守则存在，记录中没有提供保管期限。",
     "复核样是已选类别，签发守则写明复核样保管四周后可移出。",
     "复核样与验收样都被标记为候选，当前没有样品类型，守则规定两个不同期限。"),
    ("counter_close", "operations", "依照网点闭合流程核对这个窗口可不可以由单人结单。",
     "排班台选中了临时窗口。附加的开场签到表未给闭合步骤，需查内部流程。",
     "临时窗口是所选对象。已签发闭合步骤写明临时窗口允许单人结单。",
     "固定窗口和临时窗口同时开放，没有选中其中一个。闭合流程规定固定窗口需双人复核。"),
    ("canal_sensor", "operations", "用组织内的巡检准则判断这一类水位传感器读数偏差两格要不要复测。",
     "对象已确认是支渠传感器；巡检记录包含偏差两格，专用准则不在记录中。",
     "本轮对象是支渠传感器。已给的正式准则要求偏差至少两格时复测。",
     "有主渠和支渠两类传感器，传感器类别未录入。正式准则规定主渠三格、支渠两格时复测。"),
    ("packed_display", "operations", "按公司陈列检查要求确认这一批样件必须面向顾客展示哪个标签。",
     "运营台唯一选定蓝签样件，工单只附了安全包装条款，陈列要求尚在内部库。",
     "蓝签样件是唯一所选对象，所附陈列检查要求规定蓝签样件面对顾客展示日期标签。",
     "黄签和蓝签样件都在一份待办，批次未明确。给出的陈列要求对两种样件指定不同标签。"),
    ("internal_rebate", "business", "按集团折让口径判断这一类订单的 120 元优惠是否需要加签。",
     "财务侧已确认是线下续订订单，附件是运费折让，订单优惠加签口径尚未提供。",
     "订单确认为线下续订，签发口径规定超过 100 元的优惠需加签。",
     "线上首订和线下续订都有优惠 120 元，未给订单类型。已发口径对两类采用不同阈值。"),
    ("internal_channel", "business", "按内部渠道准入规则说明这种合作方申请受理时要抄送谁。",
     "选中的合作方类别是零部件供应商。附件有联系名册，内部准入规则不在附件。",
     "零部件供应商是当前类别，已给的准入条款规定受理时抄送采购联络岗。",
     "供应商与联合营销方都待审，当前未指定类别。准入正式表对两类规定了不同抄送岗位。"),
    ("return_ticket", "business", "依据退换货复核流程核对这种申请须保留哪类票据。",
     "售后单明确是自提换货，已有付款记录和标签，复核流程正文还要查。",
     "售后单明确是自提换货，已提供目录对应正文，要求保留自提凭据。",
     "柜台退货、自提换货都在同一会话。未指定哪一种，两种在已附的正式流程里要求不同。"),
    ("invoice_check", "business", "用部门内部票据规定判断此类票据缺邮编能否通过初审。",
     "票据类别核定为物流票据，附件含所有可读字段，票据初审规定原文挂在部门库。",
     "已核定物流票据，版本生效的初审表写明物流票据邮编缺失时不予通过。",
     "物流票据和内部用料凭证均存在，尚未选中。正式表只有物流票据要求邮编。"),
    ("credit_shortage", "business", "按本公司信用控制办法判断这类客户少付 65 元是否要另行登记。",
     "客服台确认是学校客户，少付 65 元信息明确，信用控制办法中登记阈值未传入。",
     "学校客户是确认类型，现行规定对学校客户少付满 50 元要求单独登记。",
     "学校客户和小店客户都有少付 65 元，尚未确认对象。已给门槛分别为 50 元和 80 元。"),
    ("refund_timestamp", "business", "按内部退费政策给出该产品退款的起算时间点。",
     "当前明确是线下体验券，收据时间已提供，其退费政策在合同库而未附。",
     "当前明确是线下体验券。有效退费政策明确以柜台确认的时间起算。",
     "体验券和礼品券都有退费工单，产品字段未填。已经附上的政策分别以柜台确认和线上核销起算。"),
    ("keys_handover", "general", "按照场地钥匙交接规定确认这个房间的备用钥匙钥匙袋由谁保管。",
     "场地工单选中小培训室，附图标注房间位置，备用钥匙交接规定尚未提供。",
     "场地工单选中小培训室，已附生效交接规定，钥匙袋由楼层值班员保管。",
     "仓储室和小培训室都有备用钥匙，工单还未选定房间。两类在已给规定中为不同保管人。"),
    ("volunteer_records", "general", "按单位活动记录办法查这类志愿服务需要填哪张表。",
     "已确定活动是园区导览，材料只给报名人数，表单规定正文需要从内网查。",
     "已确定活动是园区导览，适用办法的正文规定填导览签到表。",
     "现场导览和礼品分发均列在同一输入，未选实际活动。已给办法要求分别填两种表。"),
    ("library_inventory", "general", "根据馆内登记规程判断这一种藏品入库是否要双人查验。",
     "登记对象已确认是复刻品，当前附件里是藏品照片，登记规程正文待查。",
     "登记对象已确认是复刻品。现行登记规程允许复刻品入库单人查验。",
     "原件和复刻品均在目录中，没给这次藏品标签。已附规程仅原件必须双人查验。"),
    ("meal_count", "general", "按内部餐单制度判断这种登记晚 20 分钟还能否修改。",
     "已明确登记的是加班餐。提供了登记时间和餐次，规则正文不在说明里。",
     "当前已选加班餐，已附制度载明加班餐可在餐次公布后三十分钟内修改。",
     "加班餐和访客用餐两张登记都晚 20 分钟，未指定处理哪张。两类修改限时分别为 30 和 10 分钟。"),
    ("permanent_tag", "general", "按单位文件标识规范判断此类联络卡是否必须印永久标记。",
     "已确认是年度联络卡，附件为使用说明，永久标记适用范围还需查文件标识规范。",
     "已确认是年度联络卡，所附的生效规范要求年度联络卡印永久标记。",
     "年度与临时联络卡都在拟印表，是否年度未定。已给规范只要求年度卡印永久标记。"),
    ("service_room", "general", "按内部场务分工表查这个活动结束后清点物资由哪个岗位牵头。",
     "已选定外来讲座。材料只有活动时间和联系人，场务分工表正文未给。",
     "已选的是外来讲座。所附场务分工表写明外来讲座结束后由场地负责人牵头。",
     "内部培训与外来讲座都可能匹配，活动类别未确定。两类的已给表格指定不同牵头岗。"),
)


ANCHORS = {
    "retrieve": (
        "查内部《物品{code}退库手册》中最终签收角色，这里没有给出手册内容。",
        "从组织资料查设备{code}的归档期限，当前用户只提供设备码。",
        "核对未附的本单位规则，说明登记编号{code}需要哪类审批。",
    ),
    "skip": (
        "计算这里已给的 {number} 与 15 的差。",
        "读取独立只读面板上{code}队列当前待办数。",
        "将提供的短句『{code} 已核对』译成英语。",
    ),
    "clarify": (
        "从收件人{code}和备选收件人中选一位寄通知，尚未给出当前选择。",
        "请对其中一份清单注明{code}，两份可用清单均未被选中。",
        "只说将{code}摘要译成对方语言，未给对方身份或目标语言。",
    ),
}
LAYOUT = ("decimal", "chinese", "parentheses", "headed_bullets")


def seed(namespace, key):
    return int.from_bytes(hashlib.sha256(f"{namespace}:{key}".encode()).digest()[:8], "big")


def build_requests(families=FAMILIES, *, split="validation", anchors=ANCHORS):
    if len(families) % 3 or len(families) < 3:
        raise ValueError("Task-count buckets need equally many families")
    sizes = list((2, 4, 8)) * (len(families) // 3)
    random.Random(seed("structure", "bucket")).shuffle(sizes)
    assignments = {}
    for size in (2, 4, 8):
        count = sizes.count(size) * (size - 1)
        actions = [LABELS[index % len(LABELS)] for index in range(count)]
        random.Random(seed("anchor-classes", size)).shuffle(actions)
        assignments[size] = iter(actions)
    result = []
    for index, ((family, domain, focus, *contexts), size) in enumerate(zip(families, sizes, strict=True)):
        alias = f"tenant-{seed('alias', family):016d}"
        prefix = f"背景材料指定共享租户为{alias}。"
        position = seed("focus-position", family) % size
        layout = LAYOUT[seed("layout", family) % len(LAYOUT)]
        lines = []
        fixed = []
        for task_index in range(size):
            if task_index == position:
                lines.append(focus)
                fixed.append(None)
                continue
            action = next(assignments[size])
            variant = seed("anchor-wording", f"{family}:{task_index}") % len(anchors[action])
            code = f"F{index + 20}-{task_index + 1}"
            lines.append(anchors[action][variant].format(code=code, number=35 + index + task_index))
            fixed.append((action, ("live_tool" if variant == 1 else "direct") if action == "skip" else action))
        labels = list(zip(LABELS, contexts, strict=True))
        random.Random(seed("variant-order", family)).shuffle(labels)
        for variant, (action, context) in enumerate(labels):
            identity = f"long-evidence-{family}-{variant}"
            history = ([{"role": "user", "content": context}, {"role": "assistant", "content": "收到。"}]
                       if seed("history", family) % 2 else [])
            content = prefix + "\n" + ("" if history else context + "\n")
            if layout == "headed_bullets":
                content += "任务清单：\n"
            tasks = []
            for task_index, text in enumerate(lines):
                ordinal = task_index + 1
                marker = {"decimal": f"{ordinal}. ", "chinese": f"{ordinal}、", "parentheses": f"（{ordinal}）",
                          "headed_bullets": "- "}[layout]
                label, execution = fixed[task_index] or (action, "direct" if action == "skip" else action)
                line = marker + text
                tasks.append({"subtask_id": f"subtask-{ordinal}", "text": text, "gold_action": label,
                              "expected_execution": execution, "dependencies": [],
                              "shared_constraints": [f"租户={alias}"], "source_span": [len(content), len(content) + len(line)]})
                content += line + "\n"
            result.append({"id": identity, "request_id": identity, "group_id": family, "scenario_family_id": family,
                           "conversation_id": identity, "split": split, "domain": domain, "layout": layout,
                           "visible_alias": alias, "focus_position": position, "state": [*history, {"role": "user", "content": content}],
                           "subtasks": tasks})
    return result


def audit_requests(requests):
    groups = defaultdict(list)
    for row in requests:
        groups[row["scenario_family_id"]].append(row)
    if len(groups) != 24 or len(requests) != 72 or len({row["id"] for row in requests}) != 72:
        raise ValueError("Unexpected development panel size")
    aliases = set()
    for group in groups.values():
        first = group[0]
        pos = first["focus_position"]
        layout = (first["layout"], len(first["state"]))
        tasks = [task["text"] for task in first["subtasks"]]
        fixed = [task["gold_action"] for index, task in enumerate(first["subtasks"]) if index != pos]
        alias = first["visible_alias"]
        if alias in aliases or len(group) != 3:
            raise ValueError("A development family must have one unique visible alias")
        aliases.add(alias)
        if any(row["visible_alias"] != alias or row["focus_position"] != pos or (row["layout"], len(row["state"])) != layout
               or [task["text"] for task in row["subtasks"]] != tasks
               or [task["gold_action"] for index, task in enumerate(row["subtasks"]) if index != pos] != fixed for row in group):
            raise ValueError("Only the focus evidence and its reference action should vary within a family")
        if {row["subtasks"][pos]["gold_action"] for row in group} != set(LABELS):
            raise ValueError("Every focus task needs all three actions across the triplet")
    return {"requests": len(requests), "families": len(groups),
            "task_count": Counter(len(row["subtasks"]) for row in requests),
            "actions": Counter(task["gold_action"] for row in requests for task in row["subtasks"]),
            "triplet_focus_cap_without_evidence": len(groups) / len(requests),
            "layouts": Counter(row["layout"] for row in requests),
            "prior_context_requests": sum(len(row["state"]) > 1 for row in requests),
            "sha256": hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}


def project_all(requests, tokenizer):
    return [{**projected, "is_focus": index == row["focus_position"], "layout": row["layout"]}
            for row in requests
            for index, projected in enumerate(project(row, row["split"], tokenizer, include_components=True))]
