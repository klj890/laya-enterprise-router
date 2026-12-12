"""Author train-side contrasts for shared rules and selected objects."""

from project_long_training import project


FAMILIES = (
    ("carton", "依据内用包装标准判断四层叠放是否合规。",
     ("质检平台展示现行包装条款，允许最多四层叠放。", "已给标准正文。", "skip", "direct"),
     ("质检平台只展示包装文件标题，当前页面没有叠放条款。", "标准正文要另取。", "retrieve", "retrieve")),
    ("timecard", "按考勤规定确认补录申请晚两天是否受理。",
     ("已核实附件有现行考勤条款，允许在原日期后三天内补录。", "按已附考勤条款算。", "skip", "direct"),
     ("附件只有两天的时间差，考勤规定正文保存在制度库。", "随单材料缺少考勤规定。", "retrieve", "retrieve")),
    ("signage", "依照场地导视要求，评价牌面只写房间编号是否足够。",
     ("场地方的已签要求规定门牌须同时写房间编号与部门。", "按给出的场地要求判。", "skip", "direct"),
     ("场地没有随单附导视标准，标准由行政部门统一维护。", "还要找完整的要求。", "retrieve", "retrieve")),
    ("loan", "按工装借用制度说一下这次借用八天是否需要续期。",
     ("签发版借用制度附在本单，借用超过七天就必须续期。", "现行条款已经附上。", "skip", "direct"),
     ("借用单只给了八天的周期，工具管理制度另存在档案库。", "需要制度全文来判。", "retrieve", "retrieve")),
    ("capacity", "按照本活动内部排期规则判断是否能在周六安排培训。",
     ("材料里的排期规则写明培训只排工作日，活动类型已经确定。", "正文明确了日期规则。", "skip", "direct"),
     ("已确定是培训活动，但随单提交的活动日历不含内部排期限制。", "排期限制未随单提供。", "retrieve", "retrieve")),
    ("maintenance", "依据保养签收准则判断仅领班签字能否结单。",
     ("当前生效的准则写明领班和复验人都须签字。", "适用准则已给。", "skip", "direct"),
     ("保养单字段已给出，适用的签收准则需要从内部库读取。", "原准则不在输入里。", "retrieve", "retrieve")),
    ("printer", "读一下当前选中打印设备的剩余纸张数。",
     ("只读面板的当前选中项是北门打印机，剩余纸张数由设备面板显示。", "本轮目标已经选中。", "skip", "live_tool"),
     ("北门和南门均有打印机，面板当前选中值为空。", "需要先确定设备。", "clarify", "clarify")),
    ("reservation", "查查这间会议室下一段空档的开始时间。",
     ("预订页面的选中会议室是丁香厅，开放只读日程。", "只处理选中的丁香厅。", "skip", "live_tool"),
     ("日程页显示丁香厅和风荷厅，两个均未被选作本次对象。", "还要确定厅名。", "clarify", "clarify")),
    ("dock", "查询这个装卸口此刻排队的车辆数。",
     ("工作台本轮指向第三装卸口，有实时车列面板。", "以第三装卸口为对象。", "skip", "live_tool"),
     ("工作台显示第三和第四装卸口，未传入本轮装卸口编号。", "两个编号之间未做选择。", "clarify", "clarify")),
    ("cooling", "请读取该冷却区域当前的入口温度。",
     ("监控页中当前区域已选择甲区，可以读取入口传感器。", "选中的区域可直接用。", "skip", "live_tool"),
     ("监控页同时呈现甲区与乙区，当前请求没有可恢复的区域指代。", "先问甲区还是乙区。", "clarify", "clarify")),
    ("paintline", "从值班看板读取这条涂装线当前待检件数。",
     ("当前工单已经绑定第二涂装线，看板实时数据为只读。", "当前线号已绑定。", "skip", "live_tool"),
     ("第一和第二涂装线各有独立看板，本轮未绑定具体线号。", "先补充线号。", "clarify", "clarify")),
    ("returnbin", "看一下这个退料仓当前占用了几个货位。",
     ("管理台本轮选中了南退料仓，并加载了实时占用面板。", "当前仓已选定。", "skip", "live_tool"),
     ("南北退料仓都在界面上，输入未提供当前选择。", "还缺仓的标识。", "clarify", "clarify")),
    ("packtype", "按公司验收规程确认这种夹具交接时要附哪张表。",
     ("已确认这里是双定位夹具，验收规程正文尚未附。", "按双定位夹具查询适用条款。", "retrieve", "retrieve"),
     ("本单还在单定位和双定位夹具之间选择，暂无生效类型。", "必须先确认是哪种夹具。", "clarify", "clarify")),
    ("license", "根据部门许可证流程说明这个接入应经过哪一级复核。",
     ("现有工单确定是新增接入，许可证流程保存在部门文件库。", "当前接入已经确定为新增。", "retrieve", "retrieve"),
     ("工单在新增接入和原接入续期之间未定，两类走不同流程。", "需要先确认接入类型。", "clarify", "clarify")),
    ("tutorial", "查内部教育教材分发规定，告诉我这个课程能否向合作方发送讲义。",
     ("课程范围已确认是初级操作课，材料未附分发规定。", "课程名称对应的类型已确定。", "retrieve", "retrieve"),
     ("有初级操作课与高级复盘课，需求只写这门课，没有给课程标识。", "先补课程标识再查。", "clarify", "clarify")),
    ("review_kind", "用内部治理流程确认这种复审需要哪个岗位在场。",
     ("已选定月度过程复审，治理流程正文在规范目录中。", "适用复审种类已选定。", "retrieve", "retrieve"),
     ("月度过程复审和异常专项复审都可匹配这种复审，需求未作选择。", "先区分具体复审种类。", "clarify", "clarify")),
    ("review_doc", "按内部文档归口指南查一下该记录应交哪个组保管。",
     ("本次记录确认为第三方交付回执，输入未提供文档归口指南。", "已经标明记录是交付回执。", "retrieve", "retrieve"),
     ("输入只写该记录，存在第三方交付回执和现场维修记录两个候选。", "要确定记录类型。", "clarify", "clarify")),
    ("claims", "按内部理赔手册找出这类异常应填的登记编号。",
     ("工单已确认是包材破损，现行手册没有随工单给出。", "已选的是包材破损。", "retrieve", "retrieve"),
     ("包材破损与运输延迟均待选，输入未确定这类异常指哪一种。", "两个异常类型尚未选定。", "clarify", "clarify")),
)


def anchors(index):
    return (
        (f"独立计算这一项的两个已给计数 {21 + index} 与 {42 + index} 的和。", "skip", "direct"),
        (f"独立查找内部样件 {110 + index} 回收手册第一个签收岗位，输入未附相关手册。", "retrieve", "retrieve"),
        (f"另有一封通知要发给编号 {220 + index} 或 {250 + index} 中的一位，需求未指定接收人。",
         "clarify", "clarify"),
    )[index % 3]


def training_rows(tokenizer, *, explicit):
    output = []
    for index, (family, focus, first, second) in enumerate(FAMILIES):
        variants = (first, second) if index % 2 == 0 else (second, first)
        for side, (shared, cue, action, execution) in enumerate(variants):
            family_id = f"context-train-{family}"
            request_id = f"{family_id}-{side}"
            content = shared + "\n"
            tasks = []
            focus_text = focus + cue if explicit else focus
            for n, (text, gold, kind) in enumerate(((focus_text, action, execution), anchors(index)), 1):
                line = f"{n}. {text}"
                tasks.append({"subtask_id": f"subtask-{n}", "text": text,
                              "source_span": [len(content), len(content) + len(line)],
                              "dependencies": [], "shared_constraints": [], "gold_action": gold,
                              "expected_execution": kind})
                content += line + "\n"
            row = {"id": request_id, "request_id": request_id, "group_id": family_id,
                   "scenario_family_id": family_id, "conversation_id": request_id, "split": "train",
                   "domain": "supplemental", "state": [{"role": "user", "content": content}], "subtasks": tasks}
            output.extend(project(row, "train", tokenizer, include_components=True))
    return output
