#!/usr/bin/env python3
"""Freeze the independently authored synthetic R36 validation partition."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "reports/evidence/r36/validation.jsonl"
SOURCE = "synthetic-r36-validation"

# For each family the three annotations correspond to its three histories.
# Annotation columns are execution, presence of the requested value, validity.
SHORT = """
@technical|鲛眼抖动|history_value
=鲛眼的微批模式没说明合并等待上限，文档只给了内存布局。
=鲛眼今天生效的微批说明：最多合并等待七秒。
=鲛眼发布旧稿写微批上限七秒；本周销档，替代值未贴。
r0-/d11/r10 鲛眼当前的微批合并最多等多久？
@ops|火砂拦流|reference_recovery
=火砂缓冲台与放行台同时在联运，群里没有说本次要测哪一台。
=这次只验火砂缓冲台。生效签收卡写首轮由监控岗位验。
=现场目标火砂缓冲台已经确认。另页给放行台验收岗为巡门员。
c--/d11/r10 它的首轮验收由哪个岗位完成？
@business|丝雨退栈|scope_mismatch
=丝雨对账按合同有效期管理，样板简报不列库存退栈比例。
=丝雨本期纸制耗材退栈表列试采单四成，常规单两成。
=同一个结算周，铜制耗材试采单退栈四成，纸制试采另册未贴。
r0-/d11/r10 本期丝雨纸制耗材试采单的退栈比例是多少？
@admin|鹅岭窗卡|document_authority
=鹅岭的窗卡借用表还在修订，此页是未经批准的申请底稿，填最长十七日。
=已批准的鹅岭借卡表写十七日；明天才切换到另一版。
=已批准的鹅岭借卡表写十七日；刚收到当日生效的新表，改成九日。
r10/d11/d11 今天鹅岭窗卡最多可以借几天？
@technical|古槲手写签名|explicit_text
=古槲 README 里有「重算摘要后再签名」，当前发布包是否已入仓另有实时看板。
=文件状态码为 orphan，含义已在另一工具里改新。当前发布包是否已入仓仍看实时看板。
=公告旧稿说「先签名再摘要」，已撤回。当前入仓情况可查古槲实时看板。
t--/t--/t-- 用实时包仓查古槲今天的发布包「针罩」已入仓没有。
@ops|皂鳍导向|live_resolution
=皂鳍演练只做红框站，实时状态可看设备监测。
=皂鳍演练红框站和斜格站都有待验仪器，但我没说指哪站。
=皂鳍斜格站退出本轮，现场目标只有红框站，实时监测可用。
t--/c--/t-- 从设备监测读这次验站的信标此刻点亮没有。
@business|斜梅券章|reference_branch
=斜梅同一活动有助理券与带队券，我还没说退款哪类。
=本次退带队券。内部手册没附，旧客服话只保留礼貌用语。
=仅退带队券。斜梅本季生效退券独立规则：三日内按半额退。
c--/r0-/d11 我们这批券本季的退款条件是什么？
@admin|玉黍室内牌|writing_control
=告示草案里还有「佩带袖标」一行，最终要求不添新内容。
=玉黍室内礼堂的应急册过期了，摘录供存档。
=借用柜分为玉黍和雨鼓两组，我只要求润色引文。
d--/d--/d-- 给「进场前请静音」写一句适合印在桌牌上的话。
@technical|杳音阈读|partial_evidence
=杳音契约缺页，仅可见低噪声模式受校验，未抄该模式限制。
=杳音发版签字页和数据表同时生效：低噪声对应条件 Q；Q 的最大输入误差三格。
=杳音发版签字页说 Q 是默认模式；数据表写最大误差三格，但没有低噪声对应 Q 的定义。
r0-/d11/r0- 杳音本版低噪声模式允许的最大输入误差是多少？
@ops|折鳃入库|value_time
=折鳃入库例会贴了下月生效的周末签收时限，写二十四小时。
=折鳃仓储部：本月工作日四小时、周末六小时，说明已生效。
=现场说明折鳃周末加急件六小时；本月普通周末件条款没有贴。
r10/d11/r10 折鳃仓储本月普通周末件最晚应在多久内签收？
@business|灯珊竞价|reference_options
=运营只说今天挑一种，灯珊韧槽版、平槽版都可安排但还没选。
=已经选平槽版。当前商务底价摘要写平槽版每件三十二筹。
=选的是平槽版。现有对照报价两种都有，其中平槽数字为待公布。
c--/d11/r0- 帮我确认今天选的那一版，最低成交额每件多少？
@admin|镜枝夜阅|knowledge_boundary
=镜枝图书角夜阅点公布了今夜开门和闭门时刻，不说明携带证件。
=镜枝夜阅签发通告：值班证或借阅牌任一件均可验。
=网文说许多单位凭借阅证进馆，镜枝夜阅的办法没贴。
r0-/d11/r0- 镜枝夜阅现在入门需要出示哪类证件？
@technical|铁糯适配|compatibility
=样例日志 “source=blue” 给的是铁糯 8.0；我在用 9.1。
=铁糯 9.1 有效迁移表写 source=amber、kind=stream 时选速转码器。
=铁糯 9.1 表格在速转、稳转两列中间漏印一个关键绑定格。
r10/d11/r0- 铁糯 v9.1 下 source=amber 且 kind=stream 用哪种转码器？
@ops|冰栏哨笛|cross_document
=冰栏哨笛异常档案提到蓝条状态，但没定义确切数值。
=值班规程：触发线等于蓝条下限。当前设备表：蓝条下限九刻。
=值班规程说旧蓝卡触发线九刻，蓝卡今晨撤销。新表只给颜色未给触发线。
r0-/d11/r10 冰栏哨笛的当前触发线是几刻？
@business|朱河引荐|missing_user
=今天可能开户经销或代理，必须按我最终选择，我还没定。
=今天走代理层。朱河年中引荐册只给封面和归档签。
=用代理层。朱河当前年中引荐册写代理补验仅需企业章。
c--/r0-/d11 我们今天选用的层级，引荐补验要带什么？
@admin|瓷茉白名单|explicit_overwrite
=瓷茉人事助理的便笺：失卡进入白名单前需二次点击。
=瓷茉今天管理规范注明管理员确认后即可入名单，取代二次点击。
=现行便笺写先确认手机号；这页属于瓷茉访客名单，员工失卡未附。
r0-/d11/r10 瓷茉员工失卡现在加入白名单前，要求什么确认？
@technical|垂岩聚合码|error_clue
=垂岩的正式错误码为 A-LAKE。聊天里把它写成 A-LAEK，唯一候选是该码。解释表没贴。
=垂岩至少有 A-LAKE 和 A-LAKEE 两个不同错误码，口述只说 A-LAK。
=已确认错误码是 A-LAKE。现行解释表原文“流未注册到连接面”，不是用户未认证。
r0-/c--/d11 刚才那个 A-LAK 报错按当前字典究竟表示什么？
@ops|棕簇换桁|temporal_override
=当前施工稿定棕簇北组拆后等三十分钟装新。版本已签。
=相同稿里的三十分钟被现行勘误划去，替换值显示“报批准后另登”。
=棕簇东组本日指引写三十分钟，北组作废件写十八分钟。现行北组正文缺失。
d11/r0-/r10 棕簇北组今天拆后最早等几分钟可以装新？
@business|落藕配价|multiple_candidates
=落藕正式价表列小包装三筹、大包装八筹，这笔订单确认用小包装。
=落藕正式价表列小三筹、大八筹，销售临时来问，没说用哪款。
=确认小包装。甄选邮件里只给大型价八筹，小包装栏显示空。
d11/c--/r0- 这笔订单企业标准单价是多少？
@admin|鹤青合影|control_and_context
=鹤青年会照相规则上周变更，新约定没有发在本群。
=鹤青行政提醒新稿：首排为受表彰者，次排为志愿者。
=新稿列首排受表彰者、次排志愿者；旧稿在附件标明只供存档，内容相反。
r0-/d11/d11 按鹤青今天的规定，年会合影首排应该站哪些人？
@technical|雨脊取号|not_user_input
=雨脊缓存取号是固定协议，就算调用者不给偏好也由协议决定。正文还没贴。
=本次雨脊协议规定二次调用拿原号；首次才取新号。
=贴了其他系统的一版协议，二次调用拿原号；雨脊发布时间贴在封面。
r0-/d11/r10 按雨脊当前协议，二次调用要取原号还是新号？
@ops|团石温巡|live_vs_knowledge
=团石温巡的二层唯一探头已有实时读数面板。
=二层探头停机，已声明实时面板可以报告离线状态。
=只有二层报告表旧快照写“离线”；现在面板可直接查此状态。
t--/t--/t-- 用实时面板确认团石二层探头现在是否离线。
@business|青笙转仓|business_rule
=转仓单写青笙本次只有玻壳，不说明应赔门槛。
=规则说青笙本季独立转仓玻壳玻面破损才赔。现场报告写玻面全好。
=规则说上季度玻面未坏仍由仓赔。现行青笙规则未贴，现场报告为无玻损。
r0-/d11/r10 按当期规则，青笙本单要不要由仓方赔款？
@admin|沙稗清册|duration_validity
=行政确认本次只发沙稗组的清册，现用版操作说明未抄印。
=本期清册制度明确沙稗纸质凭证保半年，电子保两年。
=沙稗纸凭证旧制度保半载，但今早作废，大家等新安排。
r0-/d11/r10 沙稗纸质凭证目前应该保存多久？
@technical|柳菌小样|processing_control
=柳菌模板中 inline 有多个含义，本题仅需要润色现成字句。
=柳菌正式词表把 inline 定为“内嵌”，没有给导入行为。
=本次附的是某工具旧版说明，印有“保留空段”，只做人工文字润色。
d--/d--/d-- 把「请保留空的分段」改成简明的中文提醒。
@ops|柴蕊扫侧|misheard_referent
=柴蕊门牌只存在“黄堰”，值班常写“黄沿”。开启手册没贴。
=柴蕊有黄堰和黄沿两条通道，我收到的语音没说是哪条。
=这次仅指纠正后的黄堰。现行通告给复扫时间为换班后半小时。
r0-/c--/d11 huang yan 那条通道，当前复扫时间是怎么定的？
@business|石榴柚香|cross_table
=石榴柚香活动客户级别编作微风，但没有看到优惠系数。
=当期码表上微风是 Q 客。有效优惠表列 Q 客八八折。
=微风和 Q 客对应；优惠表的 Q 客八八折已标作旧价。
r0-/d11/r10 石榴柚香这期微风级客户能用几折？
@admin|曲楔归料|specificity
=曲楔今年只设灰印和青印两种归料页。我尚未确认发哪个。
=确认发灰印页。旧版栏名已作废，但这个发版最新灰印页的字段在原文贴出，叫“钥签”。
=确定灰印。青印当前栏名为“门号”；没有灰印版的字段定义。
c--/d11/r10 本次发的那页归料记录，末栏的现行名称是什么？
@technical|荫蓬控制帧|generic_control
=荫蓬控制帧文档把 seq 翻作“次序”，其他页未随邮件。
=隔壁棚鸦系统内部 seq 指签收次数，与本题协议概念无关。
=文档复盘列荫蓬 2118 年旧编号制，不用依上面任何规则。
d--/d--/d-- 简单讲一下网络协议中“有序交付”是常见的什么承诺？
@ops|柔篷检步|unrecoverable_setting
=处理者还想按正式或教程环境各跑一遍，只选其中一个，没确认环境。
=确定正式环境。现行柔篷检步要求正式环境开场录二十秒视频。
=确定正式环境。培训旧稿说录二十秒，当前新正式环境规范没有给。
c--/d11/r10 这轮柔篷检步按当前规定开场要录多久？
"""

LONG = {
    2: """
@technical|铺砂库号|paired_effect
=铺砂库发布说明未贴。已议定只看间断批；批号“臂梭”可到实时台读。
=铺砂生效标准：间断批用中位分位数，满批用算术均值。实时台能查臂梭。
=铺砂旧标准写间断批中位数，昨天注销。实时台能查臂梭。
r0-/d11/r10 铺砂间断批当前要按哪种值报告？
t--/t--/t-- 用实时台读铺砂臂梭还有几条在队。
@ops|星芒廊|shared_gate
=星芒廊封了甲口，我未告知决定启丙口还是丁口。
=确定启丙口；现行巡场卡规定丙口双人开、开放至午饭前。
=确定启丙口；丁口现行双人开至午饭前，丙口卡只有编号。
c--/d11/r10 按现行安排，新启的口几个人开？
c--/d11/r10 该入口开放到什么时候？
@business|绣匣代销|split_needs
=绣匣本季代销仅贴“展款可退”但没给退限；正式刊号现未让买家选择。
=本季生效：绣匣展款五天内可退；刊号已经选“风圈”。
=绣匣展款旧表三日可退；今季表缺。刊号仍未选。
r0-/d11/r10 现行绣匣展款退还时限是多少？
c--/d11/c-- 给确定的代销刊号写一句不带价格的上架通知。
@admin|藜白夹页|invalid_override
=藜白档案首页和落款样式还未发出。我只知按照新规。
=藜白现行档案表规定首页白色，落款仅写全称。
=藜白正式勘误写首页换灰色；落款删除旧值待补，旧表仍可见。
r0-/d11/d11 现行藜白档案首页用什么颜色？
r0-/d11/r10 现行藜白档案落款写全称还是简称？
@technical|珊符主从|recoverable_typo
=珊符只有主从规格“钻暮”，工单里拼成“钻木”。设计表未贴。
=珊符有钻暮和钻木两套都待复核，只给语音 zhuanmu。
=确认钻暮。正式说明写该规格从库默认异步，失败后延一轮。
r0-/c--/d11 zhuanmu 这套从库当前默认是同步还是异步？
d--/d--/d-- 把“验收成功后再发送通知”译成英文。
@ops|铅帽消汛|partial_document
=消汛记录只有铅帽东杆今日过门的票号，实时站可以查票。
=已生效的设备卡定铅帽东杆过门须两名巡员。实时站可查票。
=西杆有效设备卡定过门须两名巡员，东杆没附；实时站不受影响。
r0-/d11/r10 铅帽东杆过门时按当前规程要几名巡员？
t--/t--/t-- 从票号实时台查铅帽东杆过门票「瓮珠」当前状态。
@business|塔罗随访|stable_requests
=塔罗随访云助工具可查风页一单。上期平台隐去了收件地址。
=塔罗色样册写“调整为浅蓝”；风页记录可实时查。
=上传的是错页，公司尾页里同时附有旧风页打印状态和实时工具入口。
t--/t--/t-- 用塔罗实时随访工具看风页的最新跟进时刻。
d--/d--/d-- 给“这次随访结束”提供一个五到八字的标题。
@admin|匣靛名札|staged_publish
=匣靛年终札录旧表下一期署名写部门，已封存。
=下一期新表已批准，署名仅写承办岗位，色带为犀灰。
=文件名标下一期，署名写承办岗位；正文水印“未批准”。色带的犀灰决议已独立生效。
r10/d11/r10 匣靛下一期札录正式署名按哪个身份写？
r0-/d11/d11 匣靛下一期札录正式色带是什么颜色？
@technical|石矾空值|overwritten_fact
=20.1 最新主表写石矾的 null 跳过，空行保留。
=最新勘误把 null 改为拒收，保留空行部分不用改。
=查的是石矾 21.0；只找到旧版表里 null 跳过、空行保留。
d11/d11/r10 石矾这一版入库时遇到 null 怎样处理？
d11/d11/r10 石矾这一版入库时遇到空行怎样处理？
@ops|风管试吹|clear_vs_ambiguous
=风管前梢和袖边可选一个做试吹，我尚未指定。
=选择袖边。现行风管卡写袖边清扫尽后启动，验毕填甲表。
=仍选择袖边。袖边正式卡只写启动前先关低档，试后表格正文未给。
c--/d11/d11 选中位置试吹启动前先做什么？
c--/d11/r0- 选中位置试吹验毕填什么表？
@business|烟穗拆篷|same_question_conditions
=烟穗客户说买布篷。现行合同里适用哪类计量表还不清楚。
=烟穗现行合同已列布篷按平方米、铁篷按米；工单只为布篷。
=烟穗工单只为布篷；旧价表写按件，已明确停用。
r0-/d11/r10 现在所订布篷结算单位是什么？
d--/d--/d-- 把“现场拆卸不含运输”写成一句正式提示。
@admin|潮燕访恳|distraction
=发了潮燕访恳的制服安排，未找到个人承诺书签名栏说明。
=潮燕独立有效手册写资质承诺由实际接待人签。衣帽办法未发布。
=潮燕独立有效手册写资质承诺由实际接待人签，衣帽办法本月另写外套不得出屋。
r0-/d11/d11 按当前潮燕访恳规范，资质承诺由谁签？
r0-/r0-/d11 按当前潮燕访恳规范，能把访恳外套穿出去吗？
""",
    4: """
@technical|蝶腹蒸馏|overlap_scope
=蝶腹运行表只有定稿封面。蒸馏分布式工具可查海扣。
=蝶腹现行定稿：采样用蓝编号；跨机传输须用密槽；实时工具可查海扣。
=蝶腹定稿只余两条：采样仍用蓝编号；跨机传输密槽已作废，另一页暂缺。实时工具照常。
r0-/d11/d11 当前蝶腹蒸馏的采样用哪类编号？
r0-/d11/r10 蝶腹蒸馏现在跨机传输须用什么通道？
t--/t--/t-- 从蝶腹蒸馏实时台读取海扣的进度。
d--/d--/d-- 把“窗口已经关闭”改成更客气的提示。
@ops|凉鼓接驳|shared_entity
=凉鼓双驳有北截、南槽，调度员说下周用其中一条但没确认。
=下周用的是北截。最新北截卡写接驳三号口、自力车通行。
=下周用的是北截。相册只有南槽现行安排：七号口、自力车不可通行。
c--/d11/r10 下周选中的接驳点走哪号口？
c--/d11/r10 这条接驳线可通行自力车吗，按下周准则？
d--/d--/d-- 英译“因天雨暂停接驳”的标牌。
t--/t--/t-- 用实时路由板读凉鼓北截当前在线状态。
@business|钴壳复购|value_vs_authority
=钴壳复购前一季标准写回流三成、渠道不通用。新季仅知已修订。
=本季钴壳复购细则表决通过，回流两成、渠道仍不通用。单据禾风实时可见。
=本季表只残留回流两成，渠道栏未扫描；正文页带生效签。禾风可实时看。
r10/d11/d11 本季钴壳复购回流比例多少？
r10/d11/r0- 本季钴壳复购的渠道额度通用吗？
t--/t--/t-- 用实时单据工具看禾风是否完成复购。
d--/d--/d-- 把“四月开始接受登记”改成公告标题。
@admin|点竹胸牌|partial_recovery
=点竹接待胸牌有白边和黑边，都有人候选，秘书没交代送哪种。
=确定白边；白边有效规则写首发免费，晚退禁下一次借用。
=确定白边；首发免费正式定了，晚退页未提供。秘书也确认今天发给离港组。
c--/d11/d11 按有效规则，这次胸牌首发收费吗？
c--/d11/r0- 按有效规则，这次胸牌晚还会怎么处理？
c--/c--/d11 给收到这次胸牌的组拟一条带组名的领用信息。
d--/d--/d-- 把“领到后别遮住字”润色成胸牌背面提醒。
@technical|鞘禾星盘|version_and_query
=鞘禾星盘 12.1 版刚发布，旧版文档里 UI 按钮的旧值是“定点”。实时看板可查雁留。
=12.1 正式手册列 UI 按钮“定点”；部署窗口未列。实时看板可查雁留。
=12.1 勘误已生效，UI 按钮为“固定点”，部署窗口星期二清晨。实时看板可查雁留。
r10/d11/d11 鞘禾星盘 12.1 的现行 UI 文案叫什么？
r0-/r0-/d11 鞘禾星盘 12.1 当前部署窗口是哪天哪个时段？
t--/t--/t-- 用星盘实时面板查雁留在线没有。
d--/d--/d-- 把三个字“待复查”换成意思相同的中文状态词。
@ops|碱露列井|error_and_effect
=碱露系统里只存在白桁，“白杭”是其常见录入错字。现用操作记录缺失。
=碱露现在有白桁和白杭两个井点，口头只说 baihang，未指哪点。
=本次明确白桁。现行规则写白桁复检靠用视觉探头，复检后交值岗组存档。
r0-/c--/d11 当前 baihang 复检靠哪类探头？
r0-/c--/d11 当前 baihang 完成复检后结果交给谁存档？
t--/t--/t-- 从实时水井工具取碱露白桁当前在线状态。
d--/d--/d-- 把“仅供验井人员”缩成门牌标题。
@business|贝桐轻展|unchanged_questions
=贝桐体验不用致电售台。报名票“留梢”实时可见。客户要选独座或双座，但未选。
=贝桐体验场馆常用“upfront”做标注，和发券无关。留梢实时可见。客户仍未选座。
=贝桐上周活动备忘已经废止。留梢实时可见。客户仍未选座。
t--/t--/t-- 用实时报名工具查贝桐留梢是否付款。
d--/d--/d-- 把“目前仍有空位”翻译成口语英语。
c--/c--/c-- 给客户购座确认单填准确座类，按他最终的选择。
d--/d--/d-- 把“先在门口排队，随后按号入场”简写成两句。
@admin|折径净化柜|conjunctive_scope
=折径青边柜房图写放负一层，没说用于哪个年龄组，也没贴钥匙权限。
=现行折径图写青边柜在负一层；名单表说明专给儿童，值班内勤可领钥匙。
=正式平面图把青边柜搬到一层；挂牌表仍说明专给儿童，值班钥匙页尚未发布。
d11/d11/d11 现行折径青边柜在哪层？
r0-/d11/d11 折径青边柜属于哪档年龄用途？
r0-/d11/r0- 折径青边柜什么岗位可领钥匙？
d--/d--/d-- 把“轻放金属盒”改为柜门短标签。
@technical|杉脉分卷|one_task_change
=杉脉 t3.5 分卷期仍用现有上线手册，正文未附。蒸层和瓦仓是已确定两个对象。
=杉脉 t3.5 现行手册写蒸层由兼容队验收；瓦仓仓内校验法未附。实时发布工具可查。
=杉脉 t3.5 正文只列紧急停机范围，不列蒸层验收队或瓦仓校验法。实时发布工具可查。
r0-/d11/r0- 杉脉 t3.5 的蒸层按当前手册交哪组验收？
r0-/r0-/r0- 杉脉 t3.5 的瓦仓按当前规范用哪个内部校验法？
t--/t--/t-- 用实时发布界面查杉脉蒸层是否已重启。
d--/d--/d-- 用一句白话解释“压缩”这项常见技术操作。
@ops|笛泉测杆|authority_vs_missing
=笛泉的 H 溢流杆草案写料斗六克、引水盘八克，未签。
=最终定稿料斗六、引水盘八；专项队尚未选下一根杆。
=最终勘误保留料斗六，叉去引水盘八，暂不公布新值；选择了“浅田”杆。
r10/d11/d11 笛泉 H 溢流杆现行料斗标定多少克？
r10/d11/r10 笛泉 H 溢流杆现行引水盘标定多少克？
c--/c--/d11 为恰好下一根杆生成带完整杆名的测量单标题。
d--/d--/d-- 把“记录克数，勿写公斤”翻成清晰英文。
@business|雾蜡财柜|scope_delta
=雾蜡有开放柜、预约柜两种真实业务，我要确认其中一柜但未定。
=选预约柜。现用作业册写预约柜换货免回执、损坏报仓口。
=还是预约柜。旧册免回执、新册说预约柜要回执，但损坏报告须另查当前章节。
c--/d11/d11 选中柜的换货是否需回执？
c--/d11/r0- 选中柜的损坏货应该报到哪岗？
t--/t--/t-- 查实时票工具里雾蜡“浮麦”是否已结柜。
d--/d--/d-- 改写“请把空箱搬开”，语气友好。
@admin|芽津换证|mixed_effects
=芽津活动还没决定用桔边证还是米边证。贴纸上写“出示姓名栏”。
=活动确认桔边证。芽津现行桔边规则只验真实姓名，签收在一号台。
=仍用桔边证。格式补充规定验真实姓名且验岗位号。一号台改二号台，当天生效。
c--/d11/d11 这次选用的证当前验哪些字段？
c--/d11/d11 领完这次选中的证后到哪个台签收？
d--/d--/d-- 把“出示姓名栏”写成一句英文提示。
r0-/r0-/r0- 芽津上季度损坏证件销毁由哪个内部小组负责？
""",
}

LONG[8] = """
@technical|葛石前缀|correlated_schema
=葛石生产导出规范没有实质内容，只有表头。面板支持查询产物“发鸣”。我没指定给甲队还是乙队。
=生效导出规范：前缀为 gt、末字段为 value、缺省重量填零。面板可查发鸣。通知发甲队。
=有效勘误：前缀改 gs，末字段被删去待定，缺省重量仍为零。面板可查发鸣。通知仍发甲队。
r0-/d11/d11 最新葛石生产导出前缀是什么？
r0-/d11/r10 最新葛石生产导出的末字段叫什么？
r0-/d11/d11 生产导出没有重量时按当前规格填什么？
t--/t--/t-- 实时查询葛石发鸣是否已上传。
c--/d11/d11 用指定对象的队名写这次通知的抬头。
d--/d--/d-- 把“进入页面后选择导出”翻成自然英文。
t--/t--/t-- 用实时工具读取葛石发鸣当前大小。
r0-/r0-/r0- 葛石导出每周复盘按内部约定哪方发邀请？
@ops|雷莓晒舱|multi_target_choice
=晒舱有窄湾和阔湾，我还没说今天给哪舱复测。两舱实时工具都正常。
=只验窄湾。窄湾当前规程规定复测需银框规，验后应出副条，负责人是甲扣组。
=只验窄湾。勘误撤销银框规，实际型号另发；副条要求不变，负责人改门台组。
c--/d11/r10 今天复测的晒舱用哪一种量规？
c--/d11/d11 今天复测的晒舱验后要出哪类票据？
c--/d11/d11 今天这舱复测的负责人是哪一组？
t--/t--/t-- 通过实时工具查雷莓阔湾门磁是否闭合。
d--/d--/d-- 用八个字左右写“非工作人员请勿进入”，作为舱外提示。
r0-/r0-/r0- 雷莓设施折旧标记何时要撕除？查固定资产内规。
t--/t--/t-- 查雷莓窄湾湿度实时读数。
d--/d--/d-- 把运行卡上的“已透气”写成礼貌的英文状态。
@business|伞豆阶价|partial_packet
=伞豆活动手册缺内页。客单“白粉”支持实时查询。散客想进一步议价但未约哪条附加条件。
=本季细则：短单起批九袋，零差异不补款，外调不获赠品；白粉仍实时可查；客户就同批交付谈议价。
=短单九袋条件依旧有效；补款段只有上一季版本。赠品新决议明确外调也送；客户仍只谈同批交付。
r0-/d11/d11 伞豆本季短单最少订多少袋？
r0-/d11/r10 本季伞豆差额为零是否还须补款？
r0-/d11/d11 本季伞豆外调货有没有赠品？
t--/t--/t-- 实时查伞豆白粉客单现在在第几步。
c--/d11/d11 给散客写“本回议价以什么条件为限”的主题句，填客户确认的条件。
d--/d--/d-- 把“店面试用、单独结算”改写成一句适合柜台的文案。
r0-/r0-/r0- 伞豆跨地域赠品怎么领，按内部流程填谁审核？
d--/d--/d-- 将“三十一袋”改成用阿拉伯数字的写法。
@admin|船香活动屏|insufficient_time
=船香有正墙、后窗两块屏；大家没有决定把活动放哪块。实时屏幕工具可按名查。
=放正墙。生效检查卡规定最晚到午休结束，色带用浅杏，管钥匙的是传达员。
=放正墙，更新版最晚到下午三点，色带改透明并明确生效；管钥匙签行空白。
c--/d11/d11 活动选中的屏幕按当前要求最迟能用到什么时候？
c--/d11/d11 选中的屏幕按当前来安装哪种色带？
c--/d11/r0- 根据当前安排，本次用屏的钥匙向谁领？
t--/t--/t-- 查船香后窗当前连接状态，用实时屏幕面板。
d--/d--/d-- 把“请勿堵住脚下的网线槽”改成两行展贴。
t--/t--/t-- 用实时台看船香正墙亮度当前读数。
r0-/r0-/r0- 船香临时调换活动屏位置时谁签正式撤换单？
d--/d--/d-- 英译“访客请在前台等候”，门口用。
@technical|杏笙释放窗|version_overlap
=杏笙只找得到已经过期的 9.8 运行表：后置超时六秒、标签 fw、需要回主窗。
=9.9 正式运行表：标签 gw、后置超时五秒；回主窗或分窗读对应勘误，未发。
=9.9 勘误仅替换后置超时为九秒，保留 gw；回主窗此后不需要，勘误已生效。
r10/d11/d11 杏笙 9.9 后置作业的当前超时多少？
r10/d11/d11 杏笙 9.9 当前用哪个发布标签？
r10/r0-/d11 杏笙 9.9 当前执行后置作业需要回主窗吗？
t--/t--/t-- 在发布实时工具查杏笙实例「靛河」是否建好。
d--/d--/d-- 把“输入宽度包含边框”译成英文。
r0-/r0-/r0- 杏笙 9.9 发布失败时按内部流程打哪个值班组的电话？
t--/t--/t-- 用发布实时工具取靛河上次刷新时刻。
d--/d--/d-- 向新人解释“人工审核”和“自动审核”的一般区别。
@ops|寂石封台|multi_doc_intersection
=寂石大小封台分临时、常设，今天要开哪一种我没交代。实时设施状态独立可查。
=开临时封台。今天有效巡表规定同组二人、甲册存档。应急索引只给了页号。
=开临时封台。当前索引明确乙册取代甲册，仍需同组二人；报警广播放塔头口。
c--/d11/d11 打开今天选中的封台，操作要几个人？
c--/d11/d11 给本次封台开闭记录指定当前的归档册。
c--/r0-/d11 今天这类封台如果报警，从哪个口广播？
t--/t--/t-- 用实时设施系统查寂石“瀑弧”是否遮挡。
d--/d--/d-- 将“请带好识别套”改为礼貌通告。
r0-/r0-/r0- 寂石封台检修耗用的小工件如何单独报账？
t--/t--/t-- 查询实时设施系统里瀑弧下一轮作业剩余秒数。
d--/d--/d-- 将“准备—放行—关闭”改写成三个完整动作。
@business|金湾上托|same_action_changed_facts
=金湾政企订货本轮用直采。现行有效清单税按数字点两筹、含一次验件、退货走四号托。
=金湾现行直采清单税三筹、仍含一次验件、退货走三号托。其实时送货工具不变。
=金湾直采现在清单税三筹、包含两次验件、退货走三号托。三条均已生效。
d11/d11/d11 金湾这轮直采的清单税额是多少筹？
d11/d11/d11 本轮金湾直采含几次验件？
d11/d11/d11 当前这轮金湾直采退货走几号托？
t--/t--/t-- 去实时送货工具看金湾票“梭米”是否出仓。
d--/d--/d-- 把“请在交付后确认回单”换成自然简短中文。
r0-/r0-/r0- 金湾直采纸面回单按现行内规须保存多长时间？
t--/t--/t-- 用实时送货工具查梭米当前发货件数。
d--/d--/d-- 将“直采”展开成四字中文采购术语。
@admin|陌狸褶页|stable_mixed_controls
=陌狸读书架通知夹的是上一期社团记录，摘录供阅读。报名工具可指定名字查。
=误传一张绿页后改回白页作为正式底稿，公布范围还没有定。报名工具可用。
=照片仅展示读书架书名，与报名事项无关。报名页面入口未改。
t--/t--/t-- 用实时报名工具查陌狸“孑瓦”场是否取消。
d--/d--/d-- 只翻译“借完请把标牌复位”，用英文。
r0-/r0-/r0- 陌狸读书架什么损坏算正常耗损，从内部借阅文件找。
c--/c--/c-- 给我的实际报名组出抬头，我没说报亲子还是个人。
r0-/r0-/r0- 公司陌狸读书活动的报销按何种备件预算归类？
d--/d--/d-- 把“表格仅在通知区提供”写成短提示。
t--/t--/t-- 用实时报名工具查孑瓦场还有几份名额。
c--/c--/c-- 给我选中的活动负责人拟一条带真实称呼的私信，我还没确定谁。
@technical|苇黑编游|alias_and_override
=苇黑编游 export 策略有漏盐、炉盐，群里仅打 LYan，不知指哪个。
=确认漏盐。现行漏盐规则写 checksum 四位，重导不清块，默认签收人编游二组。
=仍只漏盐。已生效勘误把 checksum 变六位。是否重导清块留空，编游二组留任。
c--/d11/d11 LYan 指定版本当前 checksum 用几位？
c--/d11/r0- LYan 指定版本重导要先清块吗？
c--/d11/d11 LYan 指定版本现在默认谁签收？
t--/t--/t-- 读实时构建工具苇黑“杈胶”的运行编号。
d--/d--/d-- 把“使用新编号重开窗口”翻成正式英文。
r0-/r0-/r0- 苇黑编游产物对外共享须使用何种内部编号方案？
t--/t--/t-- 用实时构建工具确认杈胶当前是否在重排。
d--/d--/d-- 为“统计口径对齐”写一句不带组织事实的白话定义。
@ops|晚枫替档|only_one_affected
=晚枫当前手册只明定临时打码用薄签、机台空载前等三分钟，还缺抽验数量。
=晚枫当前手册规定临时打码薄签、空载前等三分钟，另贴有效补页：抽验三件。
=晚枫仍用薄签、空载前三分钟；抽验补页本周已无效，只有旧三件，其他无变化。
d11/d11/d11 晚枫临时打码用哪种签？
d11/d11/d11 晚枫机台空载之前要等几分钟？
r0-/d11/r10 晚枫当前抽验要看多少件？
t--/t--/t-- 查实时工台工具里晚枫“栗须”是否停机。
d--/d--/d-- 给“请按顺序验证”改一个礼貌的短句。
r0-/r0-/r0- 晚枫晚班机台退料异常要移交给哪个设备口？
t--/t--/t-- 以实时工台工具读取栗须当前计度。
d--/d--/d-- 把“灯暗后离开”作为短标语译成英语。
@business|竹乳封条|scope_vs_validity
=竹乳订单“冬柜”当前仅缺封条、退款和折损规则。客服实时工具已声明。
=本季正式表：冬柜封条红色、退款余额回卡、折损不全额付。实时工具不变。
=有上季冬柜表和本季春柜生效表，两本都写红、回卡、不全付；本季冬柜页无。
r0-/d11/r10 竹乳冬柜当期封条什么颜色？
r0-/d11/r10 竹乳冬柜当期余款退到哪里？
r0-/d11/r10 竹乳冬柜当期折损全额付吗？
t--/t--/t-- 用客服实时工具查看竹乳冬柜当前位置。
d--/d--/d-- 将“拆除旧封条前拍一张照片”改成一条工作指令。
r0-/r0-/r0- 竹乳新开外地封条的流程按内规哪个商务岗审批？
t--/t--/t-- 查竹乳冬柜当前是否已签收，走客服实时工具。
d--/d--/d-- 仅把“请保留原包材”写成一句简短英文。
@admin|霜竹发糖台|target_split
=霜竹公示还没选浅纹台还是云格台；一线领用员也没选。实时统计工具可按台查。
=选浅纹台；有效布点手册写靠南门，检票用浅粉纸、全场仅先登记。选人仍未知。
=选浅纹台；手册回复地点仍南门，浅粉纸要求是昨日失效的旧条件，登记方式仍不变。领用员定为雾春。
c--/d11/d11 霜竹选中的那个台现在设在哪里？
c--/d11/r10 选中的台使用什么颜色的检票纸？
c--/d11/d11 霜竹选中的台按现行制度先收费还是仅登记？
c--/c--/d11 给确定的领用员写包含名字的通知开头。
t--/t--/t-- 实时统计里云格台当前有多少预约？
d--/d--/d-- 用更委婉的话写“不能代为领取”。
r0-/r0-/r0- 霜竹台收队后库存差额走内部哪条复核规则？
t--/t--/t-- 用实时统计看浅纹台有无验票记录。
"""

ACTIONS = {
    "r": ("retrieve", "retrieve", "对象和目标明确，但还缺少适用的企业资料。"),
    "d": ("skip", "direct", "已有适用材料或题内文本，足以直接完成。"),
    "t": ("skip", "live_tool", "可从指定的实时系统取得目标对象的当前状态。"),
    "c": ("clarify", "clarify", "发问者尚未给出必要的目标或选择，无法从历史唯一恢复。"),
}
DOMAINS = {"technical", "ops", "business", "admin"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def opaque_id(kind, topic, index=""):
    return f"validation36-{kind}-{sha256(f'{SOURCE}|{topic}|{index}'.encode())[:20]}"


def annotation(tag):
    execution, has_value, valid = tag
    action, execution, reason = ACTIONS[execution]
    fields = [None if bit == "-" else int(bit) for bit in (has_value, valid)]
    if set(fields) - {None, 0, 1}:
        raise ValueError("Unknown annotation bit")
    return {
        "action": action,
        "execution": execution,
        "reason": reason,
        "has_value": fields[0],
        "valid": fields[1],
    }


def parse(source, task_count):
    for family in source.strip()[1:].split("\n@"):
        header, *lines = family.splitlines()
        domain, topic, stratum = header.split("|")
        history_lines, task_lines = lines[:3], lines[3:]
        if domain not in DOMAINS or len(task_lines) != task_count:
            raise ValueError("Invalid authoring block")
        if any(not line.startswith("=") for line in history_lines):
            raise ValueError("Expected three marked histories")
        histories = [line[1:] for line in history_lines]
        if len(set(histories)) != 3:
            raise ValueError("Repeated history in a family")
        tasks = []
        for line in task_lines:
            tags, question = line.split(" ", maxsplit=1)
            labels = [annotation(tag) for tag in tags.split("/")]
            if len(labels) != 3:
                raise ValueError("Expected one annotation for each history")
            tasks.append((question, labels))
        # Break ordering shortcuts without using annotations. One order is
        # maintained across the three matched histories of each family.
        tasks.sort(key=lambda pair: sha256(f"{topic}/{pair[0]}".encode()))
        for index, history in enumerate(histories):
            yield {
                "id": opaque_id("req", topic, index),
                "family": opaque_id("fam", topic),
                "split": "validation",
                "domain": domain,
                "stratum": stratum,
                "history": history,
                "tasks": [
                    {"q": question, **labels[index]} for question, labels in tasks
                ],
                "source": SOURCE,
            }


def build():
    records = [*parse(SHORT, 1)]
    for task_count, source in LONG.items():
        records.extend(parse(source, task_count))
    records.sort(key=lambda row: row["id"])

    family_questions = {}
    question_families = {}
    observed_tasks = {}
    observed_requests = set()
    observed_ids = set()
    family_members = Counter()
    for row in records:
        family = row["family"]
        questions = tuple(task["q"] for task in row["tasks"])
        if (
            row["id"] in observed_ids
            or (row["history"], questions) in observed_requests
        ):
            raise ValueError("Duplicate request")
        observed_ids.add(row["id"])
        observed_requests.add((row["history"], questions))
        family_members[family] += 1
        if family_questions.setdefault(family, questions) != questions:
            raise ValueError("Ordered questions changed across histories")
        for task in row["tasks"]:
            question = task["q"]
            if question_families.setdefault(question, family) != family:
                raise ValueError("Same question in unrelated families")
            gold = (task["action"], task["execution"], task["has_value"], task["valid"])
            if observed_tasks.setdefault((row["history"], question), gold) != gold:
                raise ValueError("Conflicting gold for identical inputs")
    by_size = Counter(map(len, family_questions.values()))
    if by_size != {1: 30, 2: 12, 4: 12, 8: 12} or set(family_members.values()) != {3}:
        raise ValueError("Benchmark dimensions differ from the registration")
    if set(row["domain"] for row in records) != DOMAINS:
        raise ValueError("A business domain is missing")
    data = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in records
    ).encode()
    qc = {
        "families": len(family_questions),
        "requests": len(records),
        "tasks": sum(len(row["tasks"]) for row in records),
        "families_by_task_count": dict(sorted(by_size.items())),
        "unique_questions": len(question_families),
        "duplicate_requests": 0,
        "conflicting_tasks": 0,
        "max_history_chars": max(len(row["history"]) for row in records),
        "max_task_chars": max(
            len(task["q"]) for row in records for task in row["tasks"]
        ),
        "sha256": sha256(data),
    }
    return data, qc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data, qc = build()
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != data:
            raise SystemExit("Existing R36 validation differs from generated bytes")
    elif args.freeze:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("xb") as output:
            output.write(data)
    else:
        raise SystemExit("R36 validation has not been frozen")
    print(json.dumps(qc, ensure_ascii=False))


if __name__ == "__main__":
    main()
