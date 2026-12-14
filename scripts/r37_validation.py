"""Freeze or verify the independently authored R37 synthetic validation set."""

import argparse
import hashlib
import itertools
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/evidence/r37/validation.jsonl"
DOMAINS = {"t": "technical", "o": "ops", "b": "business", "a": "admin"}
FACTORS = {
    "r": "referent",
    "f": "field",
    "t": "time",
    "s": "scope",
    "u": "tool",
    "o": "other",
}
LABELS = {
    "D": ("skip", "direct", 1, 1),
    "R": ("retrieve", "retrieve", 0, None),
    "X": ("retrieve", "retrieve", 1, 0),
    "C": ("clarify", "clarify", 0, None),
    "Y": ("clarify", "clarify", 1, 0),
    "L": ("skip", "live_tool", None, None),
    "G": ("skip", "direct", None, None),
}

# Each authored facet contains its final question and its independently labelled
# alternative background statements. One-state facets hold a subtask constant.
SHORT = """
t|f|藤窗 Bridge 的 ACK deadline 是多少？|D 藤窗 Bridge 接口表写 ACK deadline=600ms。|X 藤窗 Bridge 接口表的 retry backoff 是 600ms。|R 藤窗 Bridge 已采用平台默认 ACK 策略，版本已锁定。
o|r|上面那台锅炉的冷启审批人是谁|D 我说的是棠北锅炉，在用审批卡指定值班经理。|Y 棠北写值班经理，棠南写安全长。待处理锅炉还没选。|R 要处理棠北锅炉；卡片边上只标了值班电话。
b|t|今天归档给鸣砂合伙渠道的返点比例填多少|D 今天是 7 月 9 日，鸣砂合伙渠道自 7 月 1 日起返点为 4%。|X 今天是 7 月 9 日，鸣砂合伙渠道 4% 已于六月底失效。|X 今天是 7 月 9 日，鸣砂合伙渠道新一轮 4% 从 8 月 1 日起生效。
a|s|松帐项目组申请封存纸质原件要留几年？|D 松帐项目组的原件封存目录写了 7 年。|X 松帐的电子镜像要求保留 7 年，纸质原件走另一类。|R 松帐申请的是采购类签章原件，目录花名已经确定。
t|r|那个 CSV exporter 支持多少列？|Y 折扇和水苇两个 exporter 都在选型，折扇的表里写上限 900 列，还没说最终用谁。|D 用折扇 CSV，生产限制表中是 900 列。|R 折扇 CSV exporter 已定，查公司托管版列数上限。
o|u|现在七瓢仓二楼还有多少手持机在线？|L 七瓢仓二楼接入资产在线面板，上一班的离线导出先放一边。|D 二楼在线面板刚截数，时点就是现在，共 19 台。|Y 七瓢东仓和西仓都有二楼，截图写 19 台却没仓号。
b|f|壁兰采购的最迟撤单时间怎么填|R 壁兰用公司买断采购流程，审批已经通过。|D 壁兰最终批注写可以在周三 15:00 前撤单。|X 壁兰最终批注写周三 15:00 前要确认送达，撤单是独立字段。
a|t|雪井园区这周访客保险的免赔额是多少|X 本周是 8/10–8/16；雪井免赔额 200 元的旧包上周已停。|D 本周是 8/10–8/16；保单附页显示雪井本周免赔额 200 元。|X 本周是 8/10–8/16；雪井从下周起才执行 200 元免赔额。
t|s|鲛线客户端上线前通信审计要跑哪一级？|X 鲛线兼容测试程序只要求一级审计，客户端上线采用发布规范。|R 鲛线本次是企业托管端的正式生产发布。|D 鲛线生产签核表给出通信审计 Level 1，覆盖本次客户端发布。
o|r|把要检修的那扇气闸冷锁解除时限给我|R 今天明确维护草桥的南气闸，本地工单没写时限。|D 维护南气闸，草桥工单给这扇冷锁的解除时限是 25 分钟。|Y 草桥南北各一扇气闸，两份旧工单均写 25 分钟，排班没选对象。
b|o|穴岩礼品盒这档折扣该用哪个数字|X 收银执行单写 12%，总部促销审批页写 8%，两份均自称同日生效、没有优先说明。|D 总部当天审批确认 8%，12% 的试算稿已撤回。|R 穴岩礼品盒用当前总部促销档，销售端只写商品名。
a|s|给竹塘现场岗有薪陪护假能批几天|D 竹塘职工请假表的现场岗有薪陪护假给 2 天。|R 竹塘这个员工是现场岗，申请的是有薪陪护假。|X 竹塘所有总部岗位批 2 天，现场岗单独列在分部制度。
t|f|落星数据泵的写入窗口秒数是多少|X 所拿落星表格写读取窗口 30 秒，写入窗口未列。|R 落星泵的批次已固定，写入窗口按全部署配置说明。|D 落星泵部署单设置写入窗口 30 秒。
o|t|明天清运双鱼西巷用哪个准入码？|X 双鱼西巷的临时准入码 Q74 最后有效是今天。|D 明天的清运单已经发了，双鱼西巷准入码为 Q74。|X 双鱼西巷已印好 Q74，下周才下发启用，明天是周五。
b|r|那个试饮桶退空要扣多少押金|Y 小蓝鲸和小荆枝都在待定箱单，蓝鲸写 35 元，荆枝写 50 元。|R 已定小蓝鲸试饮桶，按企业退空政策办理。|D 选小蓝鲸试饮桶，箱单的退空扣押金写 35 元。
a|o|枫序处这个‘换休’字段怎么写英文|R 枫序处希望沿用公司系统已有的术语译名，表里只有中文。|D 枫序处术语库抄件把换休写作 compensatory time off。|G 枫序处试填稿只需自然英文，不必按公司词表。
t|u|现在榆根订阅代理健康吗|L 监测台可以实时探测榆根订阅代理，半小时前曾弹一次告警。|D 榆根在线监测刚返回 PASS，时间戳就是当前。|C 榆根灰度和正式代理独立，提单还没说要看哪套。
o|s|冬境收货口消毒喷壶应补多少毫升|D 冬境收货口值班卡写这个喷壶补 280ml。|X 冬境卸货区的另一款喷壶为 280ml，收货口设备型号不同。|R 冬境收货口本次用狭口喷壶，值班卡留了工器具编号。
b|t|波刃这笔年底联营流水要按几个点结算|X 波刃年终结算落在 12/30，4 点是截至 11/30 的标准。|D 波刃结算 12/30，其联营合约年底适用 4 点。|X 波刃年终结算 12/30，新条款从次年 1/1 才改成 4 点。
a|r|先把那个楼的值夜餐补标准告诉我|D 我报到在耕彤乙楼；乙楼排班通知给值夜餐补 26 元。|Y 我还没选耕彤甲楼或乙楼，甲楼写 26 元、乙楼写 38 元。|R 我取的是耕彤乙楼工牌，排班回执只写值夜岗。
t|o|白鸦 CLI 的默认 timezone 写什么好|G 白鸦示例用虚构公共数据，只需一个有效 IANA 时区示例。|R 白鸦示例要和公司 CLI 的生产默认值完全一致。|D 白鸦仓库的 CLI 参考页抄到 timezone=Asia/Jakarta。
o|f|河闸监控的二次核验周期是多少？|X 工单里 45 秒是首次心跳重试，二次核验是另一条规则。|D 河闸监控核验卡写二次核验周期为 45 秒。|R 河闸监控二次核验走公司东区运行配置。
b|s|栀隙会员补签最低满多少积分|R 栀隙申请人是银纽档，做周度补签，会员规则版本已确认。|D 栀隙银纽档周度补签最低 400 积分。|X 栀隙金纽档的补签是 400 积分，此次申请人是银纽档。
a|u|查一下眼下杏塔临工保险登记了几个人|C 杏塔有三个活动站和独立临工台账，申请还未选哪一站。|L 查杏塔第二站，保险登记系统支持在线计数。|D 登记页面刚刷新，杏塔第二站有效临工保险有 17 人。
t|t|这周苔径 indexer 默认 shard 数用多少|D 本周 5/11 起，苔径 indexer 仍按当前上线单分 12 片。|X 本周 5/11 起，苔径 indexer 从 5/18 起将启用 12 片。|X 本周 5/11 起，12 片那版苔径配置上周五已下线。
o|r|那台量盐秤用哪款封签|Y 瀑蜓库准备两台不同量程的量盐秤，旧封签均为 AC，轮转顺序未定。|R 这次选瀑蜓库秤 S06，按仓库设备手册封签。|D 瀑蜓库秤 S06 的当前检定表指定 AC 封签。
b|f|灼海物流对账表给客户写的燃油费率是多少|D 灼海对账表已定，燃油附加按 3.5%。|R 灼海为沿江企业客户，油费参照当前企业加收表。|X 灼海对账表列出仓储附加 3.5%，燃油字段另列且为空。
a|o|薄桐周五允许几位外部陪审同进会议|X 薄桐会务表和保卫表分别写可进 4 位和 6 位，都是星期五，均未确认优先版本。|R 薄桐周五这场现场陪审已排期，按行政外部评审规则放行。|D 薄桐周五最新会务令已盖章，限 4 位外部陪审。
t|u|现在虞港应用的 active job 有多少？|L 查虞港 beta 应用，jobs API 提供 live count。|D 虞港 beta 的 jobs API 刚返回 active_count=12。|C 虞港有 beta 与 edge 两个应用，没约定统计哪个。
o|s|青炭柴油桶的双人移位门槛是多少升|X 该页的 30 升指青炭润滑油桶，不覆盖柴油桶。|D 当值安全卡的柴油桶双人移位门槛标 30 升。|R 青炭现场待移位的是公司定规柴油桶。
b|r|把已定下那家杏仁奶供应商的打样费发我|R 已选荷琴杏仁奶工坊，价格在当前供应商主协议。|D 荷琴已入选，打样报价已确认 860 元。|Y 荷琴与屏渡都有报价说 860 元，采购签字页还没圈定哪家。
a|t|云檀本月的非标耳塞补贴每人有多少|X 现在是 6 月，云檀 80 元标准从上月最后一天起失效。|D 现在是 6 月，云檀 80 元标准在 6/1 至 6/30 有效。|X 现在是 6 月，云檀新款耳塞 80 元从 7 月启动。
"""

# In multi-task families three backgrounds are aligned within a family.
# The final questions are permuted once per family, independently of their order
# in any background. Semicolons in the source separate invariant questions.
DOUBLE = """
o|t|伞湾搬迁车今天停哪个冷库泊口？|D 伞湾当天的搬迁车单把冷库泊口分在丙门。|X 伞湾昨天走丙门，车单注明仅限昨天。|X 伞湾丙门下周才对搬迁车开放。
f|伞湾新托盘允许码几层？|D 冷迁交底明写新托盘可码四层。|X 交底的四层容易看错，那是空筐，不是新托盘。|R 新托盘型号已经锁定，码层服从冷迁规范。

t|f|银葵 webhook 的首次签名算法是什么？|X 银葵的回调验签用 HMAC-SHA256，首次签名单列。|D 银葵钩子作者已确认首次签名是 HMAC-SHA256。|R 银葵项目的 webhook build 已定，按公司集成协议。
r|拿选中的那个解析器，最大帧宽是多少？|Y 想在渔灯和磁声中选 parser，两套测试都写 96 字节，尚无选择。|D 最终选磁声，集成单确认最大帧宽 96 字节。|R 最终选磁声，开发包没有附宽度限制。

a|r|接待那一组面试者能住几晚？|R 定的是岚绩海外实习面试队，住宿按公司接待标准。|Y 岚绩社招与海外实习两队未定，社招草稿写 2 晚。|D 接海外实习队，发下来的住宿授权为 2 晚。
f|岚绩的报到专车最多等几分钟|R 岚绩报到专车已经指派，等待走行政接站条款。|D 岚绩车务交接表写专车最多等 20 分钟。|X 岚绩车务交接表里 20 分钟指发车间隔。

b|s|紫芒的经销协议首批铺货能退几成？|X 紫芒直营样品能退二成，经销合同另有条款。|R 紫芒经销走独家渠道，已签首购附件。|D 紫芒的经销附件给首批货二成退量。
t|乌棱新客赠品本周几件起发？|X 本周是 9/1 起，乌棱三件起发的活动上月底结束。|D 本周是 9/1 起，乌棱的三件起发本周有效。|X 本周是 9/1 起，乌棱的三件起发从 9/8 才开启。

t|u|栖线索引现在累计了多少拒写？|L 栖线的 live metrics 能查当班拒写。|D 当前已刷新，栖线索引拒写计数 122。|C 栖线索引部署在两座同名机房，提问尚未给区域。
f|冻谷快照保留阈值设多长？|X 冻谷表里 36h 是增量回填窗口，快照另计。|D 冻谷新配置明示快照保留 36h。|R 冻谷使用公司合规保留配置，级别已明确。

o|r|待倒罐那条线按哪个颜色封条？|D 切穗东线这次倒罐用橙色封条，交班簿已签。|Y 切穗东线和西线都申请倒罐，顺序没定；东线用橙色。|R 这班确定切穗东线倒罐，还没抄公司的封条表。
u|眼下绵堤河泵出水压是多少？|D 监控刚截数，绵堤河泵出水压为 0.6 MPa。|L 绵堤河泵的实时压力接入遥测，旧值已丢。|C 绵堤有两座泵站都叫河泵，调度没给站号。

b|r|那个栈台寄售点的保证金留多久？|Y 左螺和右螺都是备选，左螺条款写两周，没确定地址。|R 已签左螺栈台，按寄售合同保证金留存规则。|D 左螺是最终站点，确认回执写两周。
f|枞坡品牌首轮返券发给多少人|X 枞坡首轮物料可做 400 张，返券覆盖另算。|D 枞坡市场单锁定首轮返券覆盖 400 人。|R 枞坡首轮返券已排期，覆盖规模按内部预算单。

a|o|崖豆志工的签到能补录几次？|X 崖豆志工手册与人事批件同日发布，一份说 2 次，一份说 3 次。|D 崖豆志工批件说适用 2 次，手册错页已撤。|R 崖豆开展企业义工日，志工签到补录走行政条款。
s|香梳展柜模型纸箱要保留几天？|D 香梳展柜摆的是运输模型，签收表写纸箱保留 6 天。|X 香梳展柜真品纸箱留 6 天，运输模型包装另算。|R 香梳展柜模型是临时借件，请按内部展务要求。

t|t|本次曲井 agent 的退避上限从哪天算生效|X 曲井 agent 本次发布在 3 月，纸条上的 2/1 来自已退役版本。|D 曲井 agent 本次发布审批写退避上限 3/16 起用。|X 曲井 agent 本次是 3 月包，已有的 5/1 条目属于下一版。
r|新分支用的那张签名证书多久轮换|D 定了岭旗签名证书，轮换策略每 70 天。|R 新分支用岭旗签名证书，按企业证书政策。|Y 岭旗和飞漏证书都在清单，岭旗是 70 天，没定用哪张。

o|f|铜沫工房的消防演练首报发给哪个岗位？|D 铜沫的演练通知给首报岗位写了中控。|X 铜沫演练通知写中控负责复盘收件，首报另有联系人。|R 铜沫工房这次为全员夜演，首报流程按内部手册。
r|再发我这次租用场馆的停机时段|R 已租潮豆东馆，用场馆停机日历。|D 确定潮豆东馆，租单附注停机时段 10:15 到 10:25。|Y 潮豆东西馆租期都可，东馆写 10:15 至 10:25 断机，尚未签地点。

b|t|马上发出珠沼校园餐券要按什么限领数|D 今天 4/12，珠沼校园餐券现行批件为每人最多 2 张。|X 珠沼档案里的每人 2 张昨天已经终止。|X 珠沼每人 2 张是周末才启动，今天是周四。
s|瓷巷采购粮机时的账期是几天|D 瓷巷的粮机采购约定 20 天账期。|X 瓷巷的磨机账期 20 天，粮机另签。|R 瓷巷粮机走特采，应查供应商主协议。

a|r|那处新的母婴室门禁要用哪张卡？|D 选鹊森二号，母婴室使用绿色访客卡。|Y 鹊森一号二号都备选，一号可刷绿色访客卡。|R 选鹊森二号，卡片类型遵照园区门禁目录。
o|黛磬新会议桌转移的预约通道叫什么？|R 黛磬桌是大件资产搬移，得看现行行政搬移手册。|D 黛磬家具搬运批件指向内网的「移物预约」。|X 黛磬有同效的两个部门通知分别指向「移物预约」和「综合预约」，未澄清优先级。

t|s|原鹤移动端密钥的读限额是多少？|X 原鹤浏览器端读限额 220/s，移动端限额单独配置。|R 原鹤移动端使用企业 SDK，已知相应版本。|D 原鹤移动端已签配置表的 read quota=220/s。
u|岩铃缓存当前用掉多少内存|L 在线仪表可看岩铃正式缓存当前内存。|Y 岩铃有正式和测试分队，没说看哪一个；测试早班曾用 8G。|D 岩铃正式缓存刚刷新，已用内存 8G。

o|t|柴岸这班转运用哪个道口？|D 柴岸调度当天当班道口改成柳口。|X 柴岸柳口在下一班才开始接车。|X 柴岸柳口接车临时安排上一班已到期。
f|赭川地沟检修要隔几小时复查|R 赭川用地沟检修一级确认，按企业检修手册。|D 赭川当班检修签单要求 3 小时后复查。|X 赭川当班签单的 3 小时是预计工期，复查频次另列。

b|f|砾松的售后折让从哪一金额起适用？|X 砾松的 560 元写在运费门槛，售后折让另算。|R 砾松合同走特经维保，适用公司折让表。|D 砾松售后已生效的折让门槛为 560 元。
r|选好的潮汀柜组包材从哪间仓出|Y 潮汀甲、乙两组待选，甲组渠道回执写灰仓。|R 选了潮汀甲组，仓地址在供应商备货附件。|D 选定潮汀甲组，备货附件已经给出灰仓。

a|s|岑蕨楼实习生违章泊车首次扣多少？|R 岑蕨楼人员已确定是编内实习生，按公司停车规则。|D 岑蕨楼签收处罚说明，实习生初犯扣 15 元。|X 岑蕨楼长期访客首次扣 15 元，实习生不属访客政策。
u|爱丘排练室眼下有空位吗|L 爱丘东排练室接了实时预约卡。|D 爱丘东排练室状态刚更新，还有 8 个位。|C 爱丘东西排练室的空位独立，申请没写哪个。
"""

FOUR = """
t|r|那套玉浪 schema 的 nullable 上限是多少|D 已切玉浪兼容版，变更纪要写 nullable 上限 9 个字段。|Y 玉浪严格与兼容两个候选，兼容版有 9 字段上限，没选。|R 改用玉浪兼容版，按公司 schema registry 的策略。
t|风梨索引今天选哪个 compact profile|X 今天 10/5，风梨 compact 的 mint profile 昨天停用。|D 风梨索引 10/5 生效的 compact profile 是 mint。|X 今天 10/5，风梨的 mint profile 10/8 才生效。
u|实时读取荻筐索引器的运行状态|L
o|把「本轮索引已完成」译成西语|G

o|s|平鲈东轨夜班能挂几只空箱|X 平鲈西轨夜班允许挂 2 只，东轨额定值另查。|D 平鲈东轨夜班点检卡写限挂 2 只空箱。|R 平鲈临时班确定走东轨空箱，适用场站吊具规则。
u|现在蚌釉泵房的值班呼叫排队几笔|L 蚌釉中心泵房有呼叫队列面板，取当前排队。|D 蚌釉中心泵房的面板刚打印，当前排队 5 笔。|C 蚌釉有中心和备用泵房，当前排班未指明泵房。
o|报告蚌釉中心泵房的公司标准巡检周期|R
u|查栾尾仓的北面月台现在有没有占用|L

b|f|蒲楠的渠道佣金费率给我|D 蒲楠已签的渠道佣金费率是 5.6%。|X 蒲楠台账的 5.6% 是商户资金费率，渠道佣金另列。|R 蒲楠渠道等级已签，佣金按企业阶梯表。
r|选的那款板栗浆礼袋给经销商供货价多少|D 选滚荷袋，经销表给这款板栗浆礼袋 24 元。|Y 滚荷和榛笙袋还在选，滚荷经销表是 24 元。|R 选滚荷袋，板栗浆礼袋按渠道合同价。
o|帮我把价签「仅周末取货」精简成四个字|G
s|苏荞包装材料团购给医疗客户的下单计量单位是什么|R

a|t|维楸办公室下周六接访用的证件颜色是什么|X 下周六为 9/20，维楸土黄证 9/14 到期。|D 维楸 9/20 访客证已发，颜色土黄。|X 维楸新版土黄证要等 9/22 才能刷。
r|上面那个驻点的灯箱加班由哪个岗审批|Y 访榭东院是会务专员审批，西院不同，还没选驻点。|D 定东院，灯箱加班目前找会务专员。|R 东院驻点已签，灯箱加班走行政授权表。
o|咨询鳗川分部的自带雨伞报失流程|R
u|确认刺雁学习室二号门当前刷卡是否在线|L

t|u|苜原镜像的 runner 这会儿连着吗|L 苜原 has a single runner，面板能取 live status。|D 苜原 runner 刚出状态：connected。|C 苜原正在切换 runner，东园 old 和西园 new 都注册了，还没选哪个。
s|正牌槐麟 logger 能接受哪种压缩|X 槐麟 playground logger 收 gzip，正牌服务有独立白名单。|D 槐麟正式 logger 只允许 gzip，见验收便笺。|R 槐麟使用自己托管的正式 logger，服务级别已确认。
f|茂方 archive 写入速率的企业默认值是多少|R
o|将正序「校验 打包 上架」反过来写|G

o|o|棉隼通风罩的更换尺寸到底多大？|X 棉隼现行两张加工单给通风罩写 60 和 65cm，没有替代关系。|D 棉隼更换通知确认通风罩 60cm，冲突单已作废。|R 棉隼更换的是通风罩的现行型号，按内部备件册。
f|酸榴茶柜停电后多久开柜查温？|D 酸榴巡检纸写断电 12 分钟后开柜查温。|X 酸榴巡检纸写停电后 12 分钟要通知带班，开柜时间另算。|R 酸榴停电按温控柜应急档。
u|报一下蓑桥装车平台此刻的车牌识别状态|L
o|算出 18 筐分给三车每车几筐|G

b|r|那家播货店的次日补拣上限是多少箱|R 确定菜洲 C 店，补拣适用重点播货合同。|D C 店已选，签收的次日补拣上限是 14 箱。|Y 菜洲 C 和 D 两店待选，C 店补拣文件是 14 箱。
t|潮朴果糕今天第二批抽佣按百分之几？|D 今天是 3/20，潮朴第二批的 6% 从 3/18 起长期有效。|X 今天是 3/20，潮朴第二批的 6% 已于 3/19 结束。|X 今天是 3/20，潮朴第二批 6% 明晚才上线。
o|把通知「展售改在星期日」改成十字内|G
u|查看沙屿测试店一号实时收银终端是否在接单|L

a|f|余苔员工邮件代取到几点截止|X 余苔物流牌的 16:30 指公用柜关门，员工代取另有截止。|D 余苔访客台签纸说员工邮件最迟 16:30 代取。|R 余苔员工代取走前台制度，楼号已定。
s|阔草校内讲师能报纸质地图费吗|X 阔草合作讲师可报纸质地图，校内讲师适用另一章。|D 阔草内聘页批了校内讲师的纸质地图费。|R 阔草出场者是校内讲师，报销按校方制度。
u|实时检查丁霞大厅自助排号机有无掉线|L
o|给「文件在楼下」补个句号|G

t|r|新配的那个 fault replay 有多长采样窗口|Y 灰窟与花场有两种回放模式，灰窟样例标 7 分钟，尚未选。|R 选灰窟，采样窗口照内部回放配置。|D 选灰窟回放；当前采样窗口标 7 分钟。
f|石牍 USB 桥的中止指令码是哪一号|X 石牍接入说明里的 0x09 是重置，未写中止。|D 石牍厂内映射页显示中止指令 0x09。|R 石牍已锁 USB 桥型号，按内部指令分配表。
o|用一句话解释 5 秒是几毫秒|G
s|青蜂蓝图在企业预发允许 sandbox mode 吗|R

o|u|藻栅水房当前液位是几厘米|D 藻栅北水房此刻读数 72cm。|Y 藻栅有南北水房，只发了北房旧值 72cm，未点名本次。|L 要藻栅北房，按在线液位计取数。
t|明早乌池保温车走哪条码头匝道|X 明天周三，乌池 5 号匝道安排从周四替换。|D 乌池当班通知给明早保温车安排 5 号匝道。|X 明天周三，乌池 5 号匝道只用了周二一天。
s|柳琴岛箱体断电演练的标准留档格式是什么|R
o|把 2200mm 换成米写进消息|G

b|s|豆廊迷你件供货最低起单多少|D 豆廊新的迷你件协议明写 60 套起。|X 豆廊标准件起单 60 套，迷你件不走同一附件。|R 这轮签的是豆廊迷你件，按主协议的产品附表。
r|待试点那家店几点结束当日集单|D 试点听禾南铺，当前商家页显示 21:30 关集单。|R 最终试点听禾南铺，查渠道集单协议。|Y 听禾南铺、河铺都填了 21:30，试点店还未选。
u|查白鸣体验店今天已预约的试喝人数|L
o|已售 78 件共备 100 件，还剩多少件？|G

a|o|狐窗工服补领申请去哪交|X 狐窗最新两份通知互指礼宾台、人资台，各说独家受理。|D 狐窗签字更正后只到礼宾台补领。|R 确认狐窗为公司直营点，工服补领按行政流程。
t|壁鹭办公室本季度会议延时每次可报多少|D 现在是第三季度，壁鹭延时的 180 元新规 7/1 起适用。|X 现在是第三季度，壁鹭的 180 元第二季度结束就撤了。|X 现在是第三季度，壁鹭的 180 元从第四季度开始适用。
o|替「欢迎新同事」拟个更正式的标题|G
s|塘灰部婴幼儿照看假需附哪种证明|R

t|s|梧露集成端的凭证最大 TTL 是多少|R 梧露这次确定上企业集成端，凭证按环境细则。|X 梧露的本地样例写 TTL=2h，集成端另有限制。|D 梧露集成端审批已明确 TTL 为 2h。
f|瑙苇节点的优雅停止宽限期多长|D 瑙苇节点维护页的 graceful stop 写 14 秒。|X 瑙苇节点的 14 秒写的是预热，停机另配。|R 瑙苇要按当前维护标准停止节点，版本已选。
u|看苹果坞 Android build 266 现在跑完了吗|L
o|把版本号「v09.6」加上中文书名号|G

o|r|给我所选那款料桶的清扫刷型号|R 确定冰向仓的 H7 料桶，刷子按公司耗材图册。|D 已定 H7 料桶，工人拍到卡片标刷型 Y24。|Y H7、K3 桶均待选，H7 的配刷 Y24 有货。
t|下一班软芥气站压缩机的工单执行哪个版本|X 下一班是白班，软芥 R4 是刚结束的夜班专用。|D 下一白班的软芥压缩机工单已核 R4。|X 软芥 R4 从再下一夜班才启用。
u|测一下荷涡楼地下泵在线与否|L
o|把「先打卡后进库」拆成两个动作|G

b|r|这个月选中的山楂酱代理方支付几成预付款|Y 铜堰、桂藤两家代理未定，铜堰写三成。|D 最终定铜堰，代理合同本月预付三成。|R 最终定铜堰；拿现行代理付款附件。
o|草鸣样衣验收在几天内要反馈|D 草鸣催签定稿规定样衣反馈为 7 天。|X 草鸣定稿冲突：厂方和品控版都标为终稿，各写 5 天、7 天。|R 确认草鸣常规批，不涉及特急，查样衣验收协议。
s|穗榭在折扣协议中的报废冲减比怎么填|R
u|读一下工坊栗溪门店现在的预约候补人数|L

a|f|葡陵新人的工牌补做花几天|D 葡陵审批纸说补做工牌需 4 天。|X 葡陵表上 4 天是个人照片审核，补做另排。|R 葡陵人事系统确认正式新人，走补做时限。
s|兰火楼共享雨衣能借到次日几点|X 兰火的头盔可借到次日 18:00，雨衣另算。|D 兰火的共享雨衣借用小票上标次日 18:00。|R 兰火这次借的是楼里的共享雨衣，适用楼宇共享器材制度。
u|查斑蒲研讨间 402 目前是否亮预约灯|L
o|把「自备室内鞋」译成英文提示|G
"""

EIGHT = """
t|r|已选岚柱传输器的 keepalive interval 多久？|D 用岚柱 QUIC 版，验收页 keepalive 11 秒。|Y QUIC 与 TCP 两款岚柱都登记了，QUIC 样例 11 秒，没选。|R 定岚柱 QUIC，按内部客户端指南。
f|箭湄同步器的 delta_batch 默认几条？|X 箭湄页上 24 条写的是 full_batch。|D 箭湄生产表写 delta_batch=24。|R 箭湄固定为公司托管同步器。
u|椿织 staging 的 egress 流量现在多少？|L
s|公司椿织 staging 环境要求哪种熔断器？|R
o|把「已校准风险阈值」改成未来时|G
t|银盘 API 当前发布窗口几点关？|X 银盘 API 昨日的发布窗口到 20 点。|D 银盘 API 当前发布窗口至 20 点。|R 银盘 API 走当期发布日历。
o|提取 SN-TC-52 里的两位数字|G
u|报一下青碧 webhook 最新一次响应的状态码|L

o|f|磬竹冷雾机冲洗每次要循环几圈|D 磬竹冲洗值守牌写循环 3 圈。|X 磬竹的 3 圈是调匀，冲洗单独规定。|R 磬竹冲洗任务已领，设备编号 C8。
t|今晚潭兽搬运台可以上几吨？|D 今晚 9/8，潭兽搬运台限上 6 吨。|X 今晚 9/8，潭兽 6 吨标准仅限昨夜。|X 今晚 9/8，潭兽从明晚才限 6 吨。
u|查萤禾加工间两台除湿机现在连上没有|L
s|萤禾加工间除湿机的厂内更换审批人是谁|R
o|将「请空出滑梯前方」精简成六字|G
r|那一队还要补几份安全交底？|C
f|柏杲值班室现在用哪款急救箱|D 柏杲值班室已换橙色 L 款急救箱。|X 柏杲的橙色 L 款是防涝箱，急救箱未列。|R 柏杲的急救箱型号遵照公司目录。
u|看炭峡东路闸口当前有多少辆等放行|L

b|t|蕨背新店今天试吃限每人几包|X 蕨背的 3 包试吃额度昨天截止。|D 蕨背今日试吃每人最多 3 包，店端刚确认。|X 蕨背每人 3 包的试吃从明天开始。
r|最终那家墙漆施工商的违约金是多少|Y 雨锣 1.5 万，灰秋 2 万，墙漆委托未选。|D 墙漆定雨锣，合同违约金 1.5 万。|R 选雨锣墙漆，已签模板未抄金额。
u|查桂蛾新门店到此刻有无退货单|L
o|把「订金随单支付」译成英文|G
s|青笺公司零售陈列的礼盒入场费怎么算|R
f|纸杏进口款标签加价多少|D 纸杏进口款标签额外收 4 元。
r|另一个客户的箱贴上印什么地址？|C
o|十二包试吃品平分给四人，各拿几包|G

a|r|那个岗的远程面试可以申请多少时长？|R 最终走玉木排印岗，面试时长查招聘手册。|Y 排印与印装岗都在等，排印建议 40 分钟，没选。|D 玉木排印岗已定，远程面试可申 40 分钟。
f|岩梅经理培训的返程补贴是多少|D 岩梅表写经理班返程补贴 250 元。|X 岩梅表的 250 元是午餐限额，没有返程。|R 岩梅培训回执写明经理班，按行政报销标准。
u|检查镜麻前台今日访客机是否仍连接|L
o|将「已收到学习证书」改成问句|G
s|雪禾总部团体健康讲座的归档权限是什么|R
r|帮忙确认她的人事资料由哪个处室保存|C
u|查澜柜礼堂明天下午预订是否有空档|L
f|溪桥联谊会当前发几张室内通行签|D 溪桥联谊会已盖章，发室内签 16 张。

t|u|杉鸣告警代理的 ping 这会儿是多少|L 杉鸣告警代理有 ping 实时诊断。|D 杉鸣代理 ping 刚返回 18ms。|Y 杉鸣有两个告警代理，实验那台曾是 18ms，未点名。
s|萍花 connector 生产代理的 endpoint suffix 怎么配？|X 萍花 demo 后缀 /v1，生产代理另定。|D 萍花生产代理使用 endpoint suffix /v1。|R 萍花生产代理构建编号 64 按公司接入清单。
f|榛沙 agent 的 rolling restart 内部并发上限是多少|R
o|给「线索待跟进」填上英文状态文案|G
u|桥璋订单镜像在队列里当前积压几条|L
r|前面那张证书的序列号给我|C
t|归槐测试端的日志清理是否已经生效|D 归槐测试端日志清理刚生效。
o|把 A9、A7、A4 按编号从小到大排|G

o|r|选好那台驱鸟电机的噪声上限多大|Y 炉盏 F 与 T 驱鸟机待选，F 标 53dB。|D 选炉盏 F，值勤限制明确 53dB。|R 选炉盏 F，巡检按内部场地噪声表。
o|浪蒲的密封料补充量到底按什么填|X 浪蒲现行两套同权指引一个说 160g、一个 180g。|D 浪蒲已发正式更正，按 160g。|R 浪蒲已定用密封料改款，查询内部耗材目录。
u|看看悬缆 A9 工位是否已放行|L
s|心绒设备异地存放的公司封条标准是什么|R
o|算一下两组各十一只箱子合计多少|G
t|缰芹焊材更换排班何时开始用|D 缰芹工位的新焊材更换排班于明天起用。
r|另一辆车的移库清单在哪里？|C
u|查看菱柄一号装卸架的占用标志|L

b|f|茭鸢平台配送费从多少公里起加收？|X 茭鸢的 3 公里是基本服务半径，配送加收阈值单列。|D 茭鸢配送加收线为超过 3 公里。|R 茭鸢已签平台专送，按现行计价表。
s|青雏礼品代装的流水票最低几盒能开|D 青雏零售代装协议定流水票 12 盒起开。|R 青雏代装的是零售礼品，查渠道流水票细则。|X 青雏团队团单票 12 盒起开，零售代装要另查。
r|那批存货的退单编码怎么填？|C
u|目前梭棉岛试点柜台已结几单|L
o|把「订单关了」改得更客气一点|G
t|香茉区域提货券这周哪天到期|D 香茉这周的区域券于周四到期。
o|将三公斤半换算成克|G
s|墨鲣工厂首单中渠道补贴如何分摊|R

a|t|杭昼酒店联名门卡今年年会用哪色|D 杭昼年会在 11/27，新门卡自 11/20 启用，为铜色。|X 杭昼年会 11/27，铜色门卡在 11/22 作废。|X 杭昼年会 11/27，铜色门卡 12/1 才启用。
s|木夷接待实习生团餐人数上限为多少|D 木夷接待单限定实习生团餐 18 人。|X 木夷合作院校教员可到 18 人，实习生另有条款。|R 木夷确认接待的是实习生，按行政接待级别。
o|把「寄信后拍照」换成先拍照的说法|G
u|查询暖阙报告厅面板当前亮度|L
f|宋檀办公耗材柜的钥匙在谁手里|D 宋檀的耗材柜钥匙现在由前台班长持有。
r|两份卡表里另一份该送去哪层？|C
s|滟豆办公室自购的耳麦用哪一行政类别报销|R
u|实时查粉苜楼还有没有未签公文|L

t|f|鸢椿 wasm worker 的默认 buffer size 多大|D 鸢椿内部开发表的 wasm worker buffer=48KB。|X 鸢椿的 48KB 是上传 chunk，worker buffer 未填。|R 鸢椿编译选中了企业 wasm 发行版。
r|选的那个消息模板走哪个 locale|D 睿杏短信模板定为备用版，locale=zh-SG。|Y 睿杏主备模板皆在审，备用版 zh-SG，发送没定。|R 睿杏决定用备用模板，查企业投放配置。
s|玉樟测试端的配置签名根在内部哪一组|R
f|禾扇持续集成的测试阈值是多少|D 禾扇 CI 的门槛为覆盖率 78%。
u|现在雾鹊作业的磁盘写入速率多少|L
o|按字母顺序排 warm、cool、hot|G
r|给出备选分支里那个的切换计划|C
u|查询荻宫边缘日志收集器最近心跳时间|L

o|t|周五泠柳区出工要去哪条楼梯排队|X 泠柳周五施工，乌梯仅开放到周四。|D 泠柳本周五施工集合按签批去乌梯。|X 泠柳周五施工，乌梯要周六才开放。
u|现在沉岫东岸值守机的读卡是否正常|D 沉岫东岸值守机当前读卡灯为绿，状态正常。|L 沉岫东岸值守机接在线读卡自检面板，取现在结果。|C 沉岫东岸有岸上岗和栈桥岗两台值守机，没定查哪台。
s|绿岩清料标准要求什么公司挂牌样式|R
f|橙漪工道夜班的仪表最低亮度多少|D 橙漪仪表夜班最低 42%。
o|35 台平分到 5 个工位各几台|G
r|那个卸货口的照明报修入口是什么？|C
u|观测索瓶东移门眼下锁没锁|L
o|把「已完成七箱抽检」里的数量改成数字|G

b|r|最终试卖清醋的那个商家退货起点是多少|Y 奏弦与岩尘两商户未定，奏弦 6 瓶起退。|R 试卖选奏弦，退货门槛按渠道补充件。|D 奏弦清醋已经定稿为 6 瓶起退。
o|雪铃纪念册的样本追印须提交给谁|X 雪铃印厂与运营的同效通知各指定不同收样人。|D 雪铃审批页确认追印样本提交白班校对。|R 雪铃为公司委印纪念册，查内部追印流程。
f|柏砂包场甜点的最低订金多少|R 柏砂甜点包场按公司主报价。|D 柏砂包场甜点的最低订金是 180 元。|X 柏砂包场甜点的 180 元是冷链运费。
u|实时看塔棚试卖页加购物车的人数|L
r|那件礼物要随哪个门店的货走？|C
o|帮我把「预订到齐」译成法语|G
s|钵藤区域续订试饮站的公司报价权限在哪个岗|R
o|给礼盒名「十里雨」加引号|G

a|s|蕊墨编外人员工作午餐能报几次|R 蕊墨活动确定来的是编外支持人员，按行政接待类型。|D 蕊墨补充批件允许编外支持工作午餐报 3 次。|X 蕊墨编内人员能报 3 次，编外支持另有规定。
r|那栋楼周二家具运送获准用哪部电梯|Y 稞菘甲乙楼家具派送地未定，甲楼座梯 Q。|R 选稞菘甲楼，周二电梯照企业运输指引。|D 选稞菘甲楼，楼务授权周二用电梯 Q。
t|桂紫楼年终盘点当日几点开放|D 桂紫盘点当日从 07:30 开放。|X 桂紫盘点日之前是 07:30，当日例外。|R 已确定公司桂紫楼盘点日，按行政通知。
u|查询封萝员工活动中心当前扫码闸开了几台|L
r|他在报销单上的部门该填哪个？|C
s|银弓志愿活动的物资库借用需什么留证|R
o|把「自带饮用水和雨伞」拆成两个提醒|G
u|即时确认蜡珀第三接线台还有可用的插座吗|L

t|t|炉鹤 parser 今天选择哪一种 strict 配置|X 炉鹤 parser 的 strict-B 昨日退役。|D 炉鹤今日开始 strict-B，变更记录已盖。|X 炉鹤 parser 的 strict-B 从明日开始。
o|湾芽 worker 日志的 flush 设置该取多少|X 湾芽 worker 两张同权启用配置分别写 20 和 25 秒。|D 湾芽 worker 已发布唯一的 flush=25 秒。|R 湾芽 worker 生产账号已确认，设定查公司日志规则。
u|查空椿代理相同连接现在重置了几次|L
f|棕斐 API 的文件上传选项在公司生产的上限是几兆|R
o|把「停止写入然后计算」调换顺序|G
r|之前那个 webhook 绑定哪个账号？|C
s|柏衣沙盒的内存限制是多少|D 柏衣沙盒配额表写 512MB。
u|读取白逢 web runner 当前排队数|L

o|s|柞桥露天值夜归还照明桩最迟几点|X 柞桥室内值班照明桩归还限 22:00，露天桩另算。|D 柞桥交接页写露天值夜最迟 22:00 还照明桩。|R 柞桥是无遮露天岗，按公司夜间装备约定。
f|藕霞吨包抽查合格率的门槛是多少|X 藕霞材料里的 96% 是装袋收得率，抽查合格率另列。|D 藕霞质检签字页显示吨包抽查不得低于 96%。|R 藕霞吨包为入厂临存，走检验册。
r|那处临时拆围的工位编号报一下|C
u|查洪海湾当班防盗窗磁感系统有没有报警|L
o|估算每车五袋、九车总共几袋|G
t|挑石线 11 号辊的停检哪天恢复|D 挑石线签纸确认 11 号辊停检周日恢复。
u|看一下珠炭出闸编号 B73 是否在队列|L
s|麻桥配电柜更换交接必须用厂里哪张表|R

b|s|古粉软糖联名方可转移几成配额|D 古粉联名签署附件允许转移 20%。|X 古粉代工方条款是 20%，联名方需要另查。|R 古粉为联名而非代工，配额按主协议。
t|芒晴茶干特卖今天最多卖几件给同人|D 芒晴今天开始每人 5 件上限。|X 芒晴每人 5 件到昨天收市就撤。|X 芒晴的新限购 5 件从明天才上。
s|海瓦下沉市场渠道给什么并单优先级|R
u|查雪木试用营现在已到的人数|L
r|那个联系人用哪家快递回寄？|C
o|算一下三个相同礼盒共 90 元时的单价|G
u|获取偃麦日配店此刻有无缺货提醒|L
f|栖树门店为定制徽章收多少开版费|D 栖树已确认徽章开版费 90 元。

a|r|租下那个放映室的夜间清洁费怎么报|Y 映瓢内场和外场都备选，内场旧单 60 元，预订没定。|D 最后租映瓢内场，本次清洁费固定报 60 元。|R 定映瓢内场，夜间清洁费按行政租用表。
t|现在寄离职证明到池藻站用哪种信封|X 池藻淡绿信封昨天只用了一天，今天已换。|D 今天给池藻站寄离职证明用淡绿信封。|X 池藻淡绿信封印好，明天才开始用。
u|实时看散籽行政站门口等待人员还有几人|L
s|骆岛外派文书递交按企业制度由谁签收|R
o|把「会议改期了」写成公告语气|G
f|川槐书院的秋季健康讲座会场号是多少|D 川槐秋季健康讲座定在会场 3。
r|他分到的上班打卡地点在哪里？|C
u|读取霜棉书架工位预约当前停止了没有|L
"""

REASONS = {
    "D": "前文已经给出适用于该任务的答案。",
    "R": "对象和条件已明确，需查找企业内部资料。",
    "C": "前文无法确定用户指的是哪一个对象。",
    "Y": "前文有候选值，用户尚未明确应处理哪个对象。",
    "L": "对象已明确，需用实时工具查询当前状态。",
    "G": "请求所需输入齐全，可直接处理。",
}
UNUSABLE_REASONS = {
    "f": "候选值对应另一个字段，需查该字段的内部资料。",
    "t": "候选值不适用于请求时点，需查内部现行资料。",
    "s": "候选值适用范围不同，需查该范围的内部资料。",
    "o": "同等权威的材料相冲突，需核对内部有效版本。",
}


def parse_facet(line):
    factor, question, *statements = line.split("|")
    variants = []
    for statement in statements:
        code, _, history = statement.partition(" ")
        action, execution, has_value, valid = LABELS[code]
        reason = UNUSABLE_REASONS[factor] if code == "X" else REASONS[code]
        task = {
            "q": question,
            "action": action,
            "execution": execution,
            "reason": reason,
            "has_value": has_value,
            "valid": valid,
            "factor": FACTORS[factor],
        }
        variants.append((history, task))
    if len(variants) == 1:
        return variants * 3
    if len(variants) != 3:
        raise ValueError(f"Expected one or three histories for {question}")
    return variants


def build_rows():
    rng = random.Random(73734)
    sources = (
        ("short", SHORT.strip().splitlines()),
        ("2", DOUBLE.strip().split("\n\n")),
        ("4", FOUR.strip().split("\n\n")),
        ("8", EIGHT.strip().split("\n\n")),
    )
    rows = []
    for stratum, families in sources:
        for number, group in enumerate(families, 1):
            first, *remaining = group.splitlines()
            domain, first = first.split("|", 1)
            family = f"r37-val-{stratum}-{number:02}"
            facets = [parse_facet(line) for line in (first, *remaining)]
            order = list(range(len(facets)))
            rng.shuffle(order)
            variants = list(range(3))
            rng.shuffle(variants)
            for row_number, variant in enumerate(variants, 1):
                fragments = [facet[variant][0] for facet in facets if facet[variant][0]]
                rng.shuffle(fragments)
                rows.append(
                    {
                        "id": f"{family}-{row_number}",
                        "family": family,
                        "split": "validation",
                        "domain": DOMAINS[domain],
                        "stratum": stratum,
                        "history": " ".join(fragments),
                        "tasks": [facets[index][variant][1] for index in order],
                        "source": "r37-independent-blind-synthetic",
                    }
                )
    return rows


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", "", value)


def validate_rows(rows):
    histories = set()
    ids = set()
    owners = {}
    families = {}
    for row in rows:
        history = normalize(row["history"])
        if not history or len(row["history"]) >= 140 or history in histories:
            raise ValueError(f"Missing, overlong or repeated history in {row['id']}")
        histories.add(history)
        if row["id"] in ids:
            raise ValueError(f"Repeated request ID {row['id']}")
        ids.add(row["id"])
        families.setdefault(row["family"], []).append(row)
        for task in row["tasks"]:
            question = normalize(task["q"])
            if not question or len(task["q"]) >= 45:
                raise ValueError(f"Missing or overlong question in {row['id']}")
            if owners.setdefault(question, row["family"]) != row["family"]:
                raise ValueError(f"Question reused across families: {task['q']}")

    strata = Counter()
    for family, variants in families.items():
        if len(variants) != 3:
            raise ValueError(f"Expected three requests in {family}")
        first = variants[0]
        strata[first["stratum"]] += 1
        expected_width = 1 if first["stratum"] == "short" else int(first["stratum"])
        final = tuple(task["q"] for task in first["tasks"])
        if len(final) != expected_width or len({normalize(q) for q in final}) != len(
            final
        ):
            raise ValueError(f"Wrong number of distinct tasks in {family}")
        if any(
            tuple(task["q"] for task in row["tasks"]) != final for row in variants[1:]
        ):
            raise ValueError(f"Final questions or their order changed in {family}")
        if expected_width == 1:
            if len({row["tasks"][0]["action"] for row in variants}) < 2:
                raise ValueError(f"No action changes in {family}")
            continue
        actions = [[task["action"] for task in row["tasks"]] for row in variants]
        changes = [
            sum(
                left_action != right_action
                for left_action, right_action in zip(left, right)
            )
            for left, right in itertools.combinations(actions, 2)
        ]
        high = 2 if expected_width == 2 else expected_width - 1
        if not any(2 <= count <= high for count in changes):
            raise ValueError(f"No pair with the required action changes in {family}")
    if strata != Counter({"short": 32, "2": 16, "4": 16, "8": 16}):
        raise ValueError(f"Unexpected family counts: {strata}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--freeze", action="store_true", help="Write only if the path is new."
    )
    mode.add_argument(
        "--check", action="store_true", help="Compare the frozen file byte for byte."
    )
    args = parser.parse_args()
    rows = build_rows()
    validate_rows(rows)
    payload = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    if args.freeze:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("xb") as frozen:
            frozen.write(payload)
    elif OUTPUT.read_bytes() != payload:
        raise SystemExit(f"Frozen bytes differ from the generator: {OUTPUT}")
    print(
        json.dumps(
            {
                "path": str(OUTPUT.relative_to(ROOT)),
                "families": len({row["family"] for row in rows}),
                "rows": len(rows),
                "tasks": sum(len(row["tasks"]) for row in rows),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
