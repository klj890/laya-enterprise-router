"""Freeze independently authored validation questions and context fragments."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "reports/evidence/r40/blocks.jsonl"

# The letter on each line identifies the source of information the request needs.
TECHNICAL = """
cache-tide
i 潮汐 Cache 的回填并发上限呢|潮汐 Cache 的旁路预热并发上限为12。
a 帮我核对手头那个 Cache 的接入门槛|设计文档同时收录潮汐 Cache 与潮汐 Edge。
v 潮汐 Edge 的告警级别是什么|监控字典：潮汐 Edge 的回源风暴告警归 P2。
m 给一下潮汐 Edge 的通用接入负责人|潮汐 Edge 的接入事项由平台登记。
t 「回源模式切换完成」改成四字状态|
l 拉下潮汐 Cache 此刻的 hit rate|
i 潮汐 Edge 欧洲区支持哪些回源协议|潮汐 Edge 亚太区回源只支持 HTTPS。
a 我说的回源风暴，帮我查它的等级|回源风暴分别有 Cache 和 Edge 两套告警。

lens-build
m 镜匣产物签名流程归哪个小组维护|镜匣登记页将产物签名列为独立流程。
i 镜匣 release bundle 留存多久|镜匣 debug bundle 只留五天。
l 镜匣流水线 #417 卡在哪一步，刷一下|
a 那个 bundle 是不是进签名步骤|两个候选为工具 bundle 和驱动 bundle。
v 镜匣 build receipt 用什么后缀|镜匣构建回执的文件后缀固定是 .rct。
a 刚才选的那套镜匣模板放哪个路径|镜匣有原生和跨平台两套模板。
i 镜匣合并前的签名失败能重跑几遍|镜匣合并后的签名失败可重跑两遍。
t 把“镜匣签名已通过”写成英文 toast|

orbit-index
a 索引重建申请是走我说的哪个地区|月轨索引按东岭和西岬分区执行。
l 看月轨索引现在积压多少 document|
i 月轨 v4 的单批 upsert 条数限制是多少|月轨 v3 的单批 upsert 限制200条。
v 月轨冷索引是什么压缩格式|月轨冷索引标准格式是 zstd。
t 从“月轨/labs/索引组”里只取中间段|
a 我选的那张索引表能做增量吗|增量接口的候选表有事实表和标签表。
m 月轨审计索引入库前要脱敏哪些字段|月轨审计索引入库前执行字段脱敏。
i 月轨坏段 repair 的最长等待时间|月轨坏段 scan 的最长等待时间90秒。

weave-events
v 织线的 replay marker 字段拼法给我|织线回放标记字段拼写为 replay_mark。
i 织线的业务时钟落在哪个字段|织线处理时钟的字段是 process_at。
t 将“织线回放暂停，等审核”整理成标题|
a 给我拿那种织线回执的字段说明|织线回执分接收回执和投递回执。
m 织线去重 key 怎么拼|织线写入协议使用去重 key。
i 织线普通订阅允许积压几小时|织线应急订阅允许积压48小时。
a 按我准备订阅的事件找对应样例|织线支持合约同步与客户标记事件。
l 查织线订单订阅当前的消费 offset|

pebble-model
i 石籽 Parser 线上版支持哪些字段类型|石籽 Parser 的试验版目前只开放 string。
m 石籽 Parser 对反斜杠转义有哪些约定|石籽 Parser 手册设有转义章节。
t 把“石籽处理：等待确认”改成 JSON 单字段|
a 核对我现在用的石籽插件的兼容矩阵|石籽插件既有解析版，也有归一版。
i 石籽标注端忽略空值的冲突优先级|石籽服务端忽略空值时以旧值为准。
l 去工作台看看石籽批任务 908 黄了没|
a 我手里的那套石籽模型可吃西语不|石籽归档了向量模型和重排模型。
v 石籽归一器对空格串产出啥|石籽归一器把纯空格串产出为 null。

fern-flags
a 那个 Fern 开关的默认态查一下吧|Fern 有批处理开关和试读开关。
i Fern mobile 的游客组默认能看到么|Fern desktop 游客组默认不可见。
l Fern 灰度面板现在有多少启用实例|
m Fern 继承来的开关覆盖冲突听谁的|Fern 有开关继承和本地覆盖两套机制。
i Fern 的回滚窗口按多久算|Fern 的预发布观察窗口固定20分钟。
v Fern 规则集文件的编码是啥|Fern 规则集一律保存成 UTF-8。
t 给“Fern 已灰度到 5%”补一个主语|
a Fern 这边用我测试的那个环境默认值|测试候选环境有练习和影子。

kiln-queue
l 把窑口任务 J-881 最新的 phase 读出来|
v 窑口死信的错误摘要字段名是啥|窑口死信契约以 err_summary 保存错误摘要。
i 窑口延迟队列每条最多多大|窑口优先队列限定每条256 KB。
a 开下那条窑口队列的配置说明|窑口有客户导出和折扣回算两条队列。
t 提取“窑口:已重试;代码:Q7”里的代码|
i 窑口 worker 释放租约会重试几次|窑口 worker 获取租约失败重试一次。
m 窑口归档消息的消费确认方式|窑口归档流量使用专用消费器。
a 找与我选的那次回放对应的窑口排查单|窑口今早提交了东岬回放和南滩回放。

quartz-mesh
m 石英 mesh 给新服务发证的审核要求|石英 mesh 新服务证书通过工单申请。
a 实际跑的那个石英 profile 用哪个 CA|石英提供内测 profile 和预览 profile。
i 石英 mesh 新版的客户端证书有效期|石英 mesh 旧版客户端证书保留30天。
t 合并成一句话：叶节点完成，根节点待定|
v 石英 mesh 观测标签里 region 怎么写|石英 mesh 观测标签用 mesh_region 指地区。
i 石英 mesh 下载服务端公钥用哪个目录|石英 mesh 的客户端公钥放 /pub/client。
a 石英的那条边在哪看连通手册|石英跨网边分蓝线与灰线。
l 顺手探一下石英 mesh 的 blue-3 现在通不通|
"""

OPS = """
granite-shift
t “岩灰已解除观测”换成值班口吻|
i 岩灰进程卡死要几分钟报备|岩灰进程抖动超过15分钟才报备。
a 我得把岩灰那次班交给谁|岩灰周末有中班和尾班两份交接。
l 值班台现在有没有岩灰相关告警在响|
v 岩灰值班交接写到哪个栏|岩灰交接记录贴在轮班板的“夜航”栏。
m 去哪找岩灰异常自动转派说明|岩灰值班页把自动转派归到运营工具。
a 岩灰我说的那个集群该找哪个 on-call|岩灰由松岗与雁坡两组集群组成。
i 岩灰应急班的签到截止是几点|岩灰巡检班签到截至09:15。

amber-power
a 帮我算琥珀那台机柜的配电余量|琥珀 P2 机房有电商柜和归档柜。
m 琥珀空调旁路演练多久做一次|琥珀维护范围包括空调旁路演练。
i 琥珀母线 A 的报警电流设定多少|琥珀母线 B 的报警电流设为30 A。
v 琥珀 UPS 电池检测计划归哪类|琥珀 UPS 电池检测归入 D 类巡检。
a 琥珀照我定的那档做电池自检需几分钟|琥珀有短档和全量自检。
t 把“琥珀侧 4 号断路器”缩成资产名|
l 读下琥珀列头柜这一分钟的电流|
i 琥珀机房本季夜间停电演练提前几天通知|琥珀上季夜间停电演练提前两天通知。

brook-jobs
i 细溪补算失败给财务发什么邮件模板|细溪全量失败给财务用《批次未落库》。
l 看细溪清算批次 QF-19 正跑还是等锁|
m 细溪清算如何判定缺账|细溪批次落地后会做缺账校验。
a 细溪刚挑的那批能赶上窗口么|当前待处理批次有存量续跑和人工补录。
t 从“细溪：续跑中（许诺）”抽出括号内容|
i 细溪向主库写入时的断路阈值|细溪写缓存连续失败7次断路。
a 我刚下单的细溪报表到哪个岗位审|报表选择项有缺账报表与回冲报表。
v 细溪日报没数据会是什么文件名|细溪空日报统一名为 brook-empty.csv。

lantern-dns
m 灯标根域转移申请要附什么证明|灯标流程目录包含根域转移申请。
a 帮忙找我填的那个灯标子域的转移人|同工单涉及 report 和 studio 两个子域。
v 灯标内部分流的申请单叫什么|灯标内部分流使用《站点导向单》。
i 灯标内网分流每条记录最多几个目标|灯标访客分流记录最多三个目标。
a 把灯标那条域名变更的回退规范翻出来|本周有 MX 和 TXT 两类变更待办。
l 看灯标 report 子域这会儿解析到哪儿|
i 灯标 TXT 切内侧的默认 TTL 多久|灯标 TXT 切外侧默认 TTL 为300秒。
t “灯标解析接管成功”换成英文公告标题|

frost-restore
v 霜桥的校验包解包工具叫什么|霜桥校验包使用 cold-unpack 解包。
a 霜桥替我找那份快照的迁移限制|霜桥周包和月包都供迁移。
i 霜桥实际恢复前最多能跑几轮检查|霜桥模拟恢复允许跑五轮检查。
t 给“霜桥只差校验签字”改成待办事项|
m 霜桥恢复跨池并发规则有几条|霜桥的跨池恢复另有并发规则。
a 看下我说的那个霜桥备份池有没有保留期条款|霜桥备份池分铜池和锡池。
i 霜桥把对象复原到原池的时间承诺|霜桥同城复原到备用池承诺45分钟。
l 刷一下霜桥 R771 恢复目前到百分之几|

heron-scans
a 灰鹭那组业务巡检我周三该几点到|灰鹭有录单组巡检与配送组巡检。
i 灰鹭取数代理的夜检会查几项|灰鹭派单代理的夜检会查八项。
t 将“七层，灰鹭机柜，缺标签”排成工单标题|
l 拉一下灰鹭巡检看板最新的未检数|
v 灰鹭巡检拍照要存成什么格式|灰鹭巡检照片统一保存为 JPEG。
a 我订的那个灰鹭点位要不要带梯子|灰鹭现场点位有岩台和芦台。
m 灰鹭月检外包跟班需要哪些资质|灰鹭月检允许外包人员跟班。
i 灰鹭巡更异常三次交给谁|灰鹭漏打卡三次交给排班主管。

harbor-paging
i 海栈 webhook 的月上限是几条|海栈邮件通道月上限为8000条。
v 海栈人工补发工单选哪个分类|海栈人工补发在工单选“续触达”。
a 按海栈我负责的那一路查消息频控表|海栈的客服通道有工位端和移动端。
m 海栈怎么计批量告警的去重周期|海栈批量告警会根据周期聚合。
a 给发到海栈那个通知组的静默规程|海栈按收件对象设一线组和经理组。
i 海栈平台故障发短信时最多几次|海栈仓储故障发短信最多四次。
l 现在海栈待发送的手机通知还剩多少|
t 把“海栈通知恢复/仍有积压”变成两条 bullet|

ridge-dock
m 岭口夜间收货谁能签免验单|岭口夜收设有免验流程。
l 查岭口卸货位 8 眼下是否空着|
a 我所在的岭口那排月台，给我车辆限高|岭口月台分一排和二排。
i 岭口西门加急通行证可用几天|岭口北门加急证限签发当天用。
a 查待卸那辆岭口车要不要提前预约|本班待卸是冷藏车和侧帘车。
v 岭口的坏车临停位置在哪|岭口故障车辆停在通道末端 L 位。
t 翻译“岭口月台等车确认”为英文|
i 岭口承运商预约可提前几天撤掉|岭口司机报到预约可提前24小时撤掉。
"""

BUSINESS = """
petal-renewal
v 花简试用转正记在哪类订单里|花简试用转正登记为“体验续接”订单。
i 花简教师版做迁移时折旧折多少|花简社团版迁移时统一折旧3%。
a 想知道我刚选的那档花简续购留几席|花简报价页可选十席包和五十席包。
l 拉花简今天转正式订单的笔数|
m 花简月付转年付的当期账单如何拆|花简允许月付客户从账单页发起转年付。
t 压成一个短句：花简试完续约，折扣待定|
a 给我那次花简延长试用的审批链|花简的展会试用与伙伴试用都支持延长。
i 花简续约提醒的首发间隔多长|花简降档提醒在生效前七天首发。

canal-refund
a 按我那张河埠券找退款可抵扣项|河埠同时发放早享券和补差券。
i 河埠活动券被拆单核销怎么退|河埠档期券拆单核销后按未开场订单退。
l 河埠后台查 R-902 退款到哪个状态|
m 河埠月底会怎么记账跨期退款|河埠把跨期退款单列为结算异常类别。
i 河埠给客户退补差服务费能退几成|河埠给渠道退补差服务费最多八成。
a 客服我选的那条河埠退款该用哪种话术|河埠有自助退款和经理介入两条路径。
v 河埠退款的公开说明归到哪个帮助页|河埠退款说明放在“订单后续”帮助页。
t 提取“河埠退款 26 元，运费另计”的金额数字|

mallow-catalog
i 锦葵样品位的审核多久出结果|锦葵翻新品位审核两天出结果。
t “锦葵下架后仅售后可见”改成客服问答|
m 锦葵套装上架报送哪些部件信息|锦葵套装要先过组合清单校验。
v 锦葵清单里换代选件叫什么|锦葵价目清单把换代选件称为“替补款”。
a 锦葵那种限制单元到底怎么定价|锦葵限制单元包括附加包与区域包。
i 锦葵经销目录的图册能放几页|锦葵直销目录的图册最多12页。
l 到目录看锦葵 3AC 目前展示哪个主图|
a 刚勾选的锦葵店面归哪个类目经理|店面多选项是企业店和联合店。

island-settlement
l 查海岛商户 M8 现在挂了多少待结款金额|
i 海岛企业联营结算每单最少多少|海岛个人联营结算每单最低1元。
a 我用的那个海岛结算渠道到账多久|海岛渠道包括分账钱包和企业打款。
t 改成表头：海岛账单未核对的订单数|
m 海岛对账对方拒收时要上传哪几页|海岛双边对账允许一方标记拒收。
i 海岛月末冻结账户允许几次补结|海岛临时冻结账户获准补结一次。
v 海岛年度核销备注固定打什么标签|海岛年度核销备注统一打 FIN-YEAR。
a 对应我说的那种海岛账期要从哪天起算|海岛接受自然期和签约期两种账期。

grain-campaign
v 禾露试吃回访归哪个活动池|禾露试吃回访都归“微尝”池。
a 查我定的那场禾露活动能不能拼达人券|禾露春季档有直播试吃和线下集点。
i 禾露未成交加购券在首轮给几张|禾露未成交浏览券首轮给两张。
l 看禾露试吃到现在核销掉几份|
i 禾露市集展位买十免一到哪天|禾露市集展位买五免一签到日前截止。
a 新分来的那群禾露客户礼品等级是什么|禾露礼品人群候选有潜在加盟者与老买家。
m 禾露会员家属能否领门店见面礼|禾露对会员家属另设礼品领取规则。
t 给“禾露见面礼还有余量”去掉品牌名|

kite-pricing
i 巡鸢联运 SKU 不满箱的收费依据|巡鸢自营 SKU 不满箱按实际件数收费。
a 我正在算的那种巡鸢价格是否含外包装|巡鸢有协议价和新客价。
v 巡鸢价单里的末公里服务怎么缩写|巡鸢价单用 LM 表示末公里服务。
m 巡鸢二次派送能申请何种减免|巡鸢的二次派送支持申请减免。
l 看巡鸢台账当前登记了几个待报价的询单|
t “巡鸢运输报价今天有效”改成日文|
a 按照我选的那个巡鸢目的地找区域附加费|漫游区和港湾区两地均可下单。
i 巡鸢近郊返程空载费怎么起算|巡鸢近郊去程空载费从5公里起算。

mosaic-partners
m 拼图银级代理转签需补哪些盖章件|拼图允许银级代理提交转签申请。
i 拼图分销伙伴解约需提前多少日|拼图展陈伙伴解约须提前20日。
l 检查拼图伙伴 P166 目前通过身份核验没|
a 我手上的拼图代理名册该哪组复审|拼图有本地代理名册和外埠代理名册。
v 拼图跨境新伙伴进群时昵称加啥前缀|拼图跨境新伙伴群昵称用 INT- 开头。
a 把这次拼图提交的那个合作等级门槛查全|拼图业务伙伴等级可选协作与深度。
i 拼图伙伴秋季绩效哪天锁定|拼图伙伴春季绩效在6月12日锁定。
t 将“拼图伙伴满意，下次再聊”写成会谈纪要句|

copper-returns
a 我经手的那种铜铃退换单会自动派谁|铜铃退换单分质量与尺码。
t 改成“单号在前”：铜铃换货登记，CR-88|
i 铜铃直营网店线下自提订单退件归哪仓|铜铃联营柜台线下自提退件归栗北仓。
m 铜铃换货超过一次如何核对凭据|铜铃支持在换货台登记重复换货。
v 铜铃半价换购退回按哪个异常码录|铜铃把半价换购退回记为 HX。
l 铜铃退货单 CR-86 现在有没有入库扫码|
i 铜铃高值品异地换新的验收时限|铜铃高值品原址换新的验收时限是72小时。
a 刚说的那个铜铃退件周转筐能放哪|退件周转筐分折叠款和保温款。
"""

ADMIN = """
willow-rooms
v 柳岸访客间钥匙领用记在哪本本子|柳岸访客间钥匙登记在“门岗交接簿”。
i 柳岸 202 小会议室一场能坐几人|柳岸 220 小会议室限坐九人。
a 给我想借的那个柳岸房间的外带餐规则|柳岸可借用庭院厅与静音厅。
m 柳岸连借两晚的物业审核要多久|柳岸过夜连借申请需物业核准。
l 柳岸静音厅今晚七点还能预订吗，查日历|
a 我想要的柳岸胸卡去前台哪个窗口|柳岸胸卡可选临时卡和陪同卡。
i 柳岸主楼访客最晚几点签离|柳岸副楼访客须于18:30前签离。
t 将“柳岸门牌不要改”为肯定式便签|

acorn-learning
a 查查我正在学的那门橡子课补交期限|橡子开放财务基础和流程入门。
l 到橡子培训后台数下今天签到多少人|
m 橡子邀请外聘同事旁听要交什么材料|橡子旁听申请允许登记外聘人员。
i 橡子初阶实操不及格可补考几次|橡子初阶笔试不及格可补考两次。
t 把“橡子课下周二照常上”写进一句通知|
i 橡子讲师线上录课的时薪多少|橡子讲师线下授课的时薪为180元。
v 橡子的部门辅导员在通讯录挂什么角色|橡子部门辅导员统一挂“研习联络人”。
a 手头那款橡子结业证明落款怎么写|橡子开具学员证明与志愿助教证明。

plum-expenses
i 梅签交通小额垫付的免审金额多少|梅签文印小额垫付在60元以内免审。
a 我那项梅签支出根据哪个类别核销呀|梅签表单提供交流和维护两种费用类别。
l 查梅签开销单 MC-172 目前到了谁手里|
v 梅签里会务酒店预付须选哪种币别|梅签会务酒店预付单一律选人民币。
m 梅签月结打回重报时票据如何复用|梅签月结打回后可重新提交同一笔费用。
i 梅签异地餐费当天封顶几块|梅签异地住宿每天封顶280元。
a 翻翻我选的梅签票种的校验准则|梅签有普通收据和电子专票两类入口。
t 拆成两行字段：梅签、车费、三十元|

silk-onboard
t 用较正式语气写“丝桥报道别忘带电脑”|
m 丝桥临时工首日刷脸在哪办|丝桥首日办理项包括临时工门禁登记。
a 我说的丝桥入场批次还要做哪项培训|丝桥周一有早批和午批两组。
v 丝桥兼职导师借书证用什么颜色|丝桥兼职导师借书证为湖蓝色。
i 丝桥实习导师的权限确认要几级签字|丝桥全职导师权限确认须两级签字。
l 进丝桥门禁管理看新人 U663 卡激活了没|
i 丝桥外地新人安排宿舍多久|丝桥外地返聘人员可住一个月。
a 按选的那个丝桥合同发模板|丝桥备有临聘和项目制合同。

bamboo-post
m 竹亭寄回空箱必须给邮务台哪些单据|竹亭空箱回寄列在循环包材服务菜单。
v 竹亭门卫代收快件贴纸是什么颜色|竹亭门卫代收的专用贴纸是橙色。
a 竹亭我那份邮包该找哪班收发员|竹亭今日有正午班和晚间班。
i 竹亭出站保价信封的温度标签怎么选|竹亭到站保价信封统一贴常温签。
l 帮查竹亭里包裹 ZX809 最新一次扫描时间|
a 那条竹亭跨楼递送线最迟几点走|竹亭午后对开的两条线叫北廊线和南廊线。
t 仅保留“已由竹亭转寄：一箱练习册”的物品名|
i 竹亭跨楼递送周日最晚收件几点|竹亭跨楼递送周一最晚17:40收件。

jade-access
a 我选的那张玉池卡有权限开园区哪道门|玉池列有演示卡和参会卡。
i 玉池外部讲师能领多长时间的通行码|玉池面试候选人的通行码管用八小时。
v 玉池临时车牌的授权登记谁负责|玉池临时车牌授权由南岗组登记。
t 把“玉池停车授权已经作废”改成四字状态|
i 玉池库房访客提前几天审批可入内|玉池库房员工必须提前一天提交审批。
m 玉池多园区办公卡到期要交回哪位|玉池跨园区卡走专门的回收流程。
a 帮查我选的那个玉池会客点周末接待规则|玉池会客点有浮厅、连亭。
l 玉池 IDs 8848 这张临时卡目前有效不，帮核|

sparrow-leave
i 雀巷年假长假段提交须提前几个工作日|雀巷年假短假段须提前三个工作日。
a 给我算雀巷那种假的最小可申请时长|雀巷请假项目有育儿假和陪护假。
v 雀巷外派返岗当天假条打何标记|雀巷外派返岗当日用“衔接”标记。
l 到雀巷考勤台看工号 E69 还剩几天年假|
t 把“雀巷请假说明：上午要复诊”改成一句请求|
m 雀巷可用哪些凭证申请志愿服务假|雀巷假别目录新增志愿服务假。
i 雀巷新员工结转的补休在何时清零|雀巷主动离职员工的补休在离职日清零。
a 雀巷那一组班取消了，调休找谁签|雀巷周日排了两组待确认，地宣与会务。

paper-archive
v 宣桥合同纸本案卷封面印什么字样|宣桥合同纸本案卷封面印“协议存档”。
m 宣桥人事卷借去展览后如何验收|宣桥人事卷有展览调阅入口。
l 调阅台查宣桥纸档 H27 现在谁借着|
i 宣桥采购卷取出复印时能留桌上多久|宣桥采购卷取出拍照时最多留桌20分钟。
a 按我点的那个宣桥封签找批准人|宣桥封签供选借阅封签、移库封签。
i 宣桥培训档案电子件销毁保留什么记录|宣桥培训档案纸件销毁留见证人签字。
t 将“宣桥出借簿待补盖章”转成三项关键词|
a 帮我找那柜宣桥档案的换锁要求|宣桥器材表列出柚木柜和冷钢柜。
"""

DOMAINS = {
    "technical": TECHNICAL,
    "ops": OPS,
    "business": BUSINESS,
    "admin": ADMIN,
}
LABELS = {
    "m": ("retrieve", "missing", "资料未给出请求所需的信息"),
    "i": ("retrieve", "invalid", "现有值的适用条件与请求不同"),
    "v": ("direct", "valid", "相关背景足够回答请求"),
    "a": ("clarify", "ambiguous", "需用户指定所指选项"),
    "l": ("live_tool", "tool", "须通过实时工具读取当前状态"),
    "t": ("direct", "transform", "可用用户提供的内容直接转换"),
}
EXPECTED_FACTORS = Counter({"m": 1, "i": 2, "v": 1, "a": 2, "l": 1, "t": 1})


def normalize(question: str) -> str:
    words = unicodedata.normalize("NFKC", question).casefold()
    return "".join(char for char in words if char.isalnum())


def build() -> bytes:
    records = []
    families = set()
    questions = set()
    contexts = set()
    for domain, corpus in DOMAINS.items():
        groups = corpus.strip().split("\n\n")
        if len(groups) != 8:
            raise ValueError(f"{domain}: expected eight families")
        for group in groups:
            slug, *lines = group.splitlines()
            family = f"r40-{slug}"
            if family in families or not re.fullmatch(r"[a-z]+-[a-z]+", slug):
                raise ValueError(f"{family}: invalid or duplicate family")
            families.add(family)
            counts: Counter[str] = Counter()
            context_chars = 0
            tasks = []
            for line in lines:
                label, pair = line.split(" ", 1)
                q, h = pair.split("|")
                key = normalize(q)
                if not key or len(q) > 39 or key in questions:
                    raise ValueError(
                        f"{family}: invalid or duplicate question ({len(q)})"
                    )
                if h and h in contexts:
                    raise ValueError(f"{family}: duplicate context")
                if q != q.strip() or h != h.strip():
                    raise ValueError(f"{family}: leading or trailing whitespace")
                if bool(h) != (label in {"m", "i", "v", "a"}):
                    raise ValueError(f"{family}: context does not match factor")
                execution, factor, reason = LABELS[label]
                questions.add(key)
                if h:
                    contexts.add(h)
                counts[label] += 1
                context_chars += len(h)
                tasks.append(
                    {
                        "q": q,
                        "h": h,
                        "execution": execution,
                        "factor": factor,
                        "reason": reason,
                    }
                )
            if counts != EXPECTED_FACTORS or context_chars > 155:
                raise ValueError(
                    f"{family}: factors {counts}, context chars {context_chars}"
                )
            records.append(
                {
                    "family": family,
                    "domain": domain,
                    "split": "validation",
                    "tasks": tasks,
                }
            )
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in records
    ).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = build()
    if args.freeze:
        with OUTPUT.open("xb") as target:
            target.write(expected)
    elif OUTPUT.read_bytes() != expected:
        parser.exit(1, "Frozen validation data differs from the authored data.\n")
    print(f"32 families, 256 tasks, SHA-256 {hashlib.sha256(expected).hexdigest()}")


if __name__ == "__main__":
    main()
