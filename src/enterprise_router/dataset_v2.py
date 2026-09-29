"""AI-authored natural Chinese scenarios; no customer or expert annotation.

Every table row is a separately authored scenario, not a decorated paraphrase.
Held-out tables are authored separately and never used by the builder as train.
The pipe format is reason|user, reason|assistant|user, or reason|user|assistant|user.
All enterprise names, conversations, and supplied text are fictional scenarios.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


REASONS = {
    "product": "任务已明确，但答案依赖本企业产品能力、授权或兼容约定，未在对话中提供。",
    "policy": "需要当前组织的政策或适用条件，不能用通用常识替代未提供的企业规则。",
    "process": "询问本企业实际流程、责任或审批关系，需要组织资料补足答案。",
    "history": "需要本企业历史决策、复盘或记录，当前对话未提供这些资料。",
    "mixed": "实时数据可以由工具取得，但判断同时依赖未提供的组织标准或历史资料。",
    "contract": "问题依赖本企业客户、渠道或供应商合同约定，所需条款未提供。",
    "public": "请求一般知识或标准解释，没有要求补充企业专有规则。",
    "generic": "任务是可按通用方法完成的创作、建议或技术操作，不依赖企业专有约定。",
    "provided": "对话已经给出完成该任务需要的全部文本或数据，无需追加企业资料。",
    "live": "任务只要求实时状态、日志、列表或业务记录工具查询，不要求企业静态知识。",
    "calculate": "所需数值已经给出，只需计算或排列，未要求企业阈值或政策。",
    "referent": "请求依赖未指明的对象或指代，现有历史无法唯一恢复，需先澄清。",
    "asset": "需要处理的文件、文本或附件没有给出，且没有可定位的对象，需补充输入。",
    "selection": "已有多个候选对象但最新请求未说明选择哪一个，不能猜测。",
    "task": "只有笼统的处理要求，缺少具体任务或目标，即使知道领域也不足以执行。",
}
LABEL_CODES = {
    "retrieve": {"product", "policy", "process", "history", "mixed", "contract"},
    "skip": {"public", "generic", "provided", "live", "calculate"},
    "clarify": {"referent", "asset", "selection", "task"},
}


SCENARIOS = {
    "train": {
        "technical": {
            "retrieve": """
product|你问的晨星桌面客户端是我们交付给银行的国产化版本。|它在统信 UOS 上能用硬件加密钥匙吗？
process|这次修改的是我们支付网关的请求去重逻辑。|合并代码之前还要谁来签字？
contract|客户用的是我们按席位出售的建模工具，不是开源版。|临时外包人员的席位也算进合同数量吗？
product|客户的数据不能出园区，但想用我们的语音转写。|我理解你在问本地部署能力。|模型更新一定要连外网吗？
history|我在整理我们订单服务为什么拆成三个子服务。|你需要了解当年的设计取舍。|当时为什么把结算单独拿出来？
mixed|测试环境刚跑了压力测试，P95 是 420ms。|这是我们面向渠道的票务接口。|按产品对外承诺，这算达标了吗？
policy|项目要接入我们统一的数据目录，里头有身份证号字段。|需要考虑组织的数据分级要求。|这种字段允许给合作方的测试账号看吗？
product|咱们移动端的离线草稿换手机后还能找回来吗？
product|同一租户能不能把海外用户和境内用户放在不同数据区？
process|我们的仓库准备开启自动发版，发布密钥该找哪个团队申请？
history|原来图片存储放在自建机房，后来迁走的原因是什么？
product|客户买了报表组件授权，还能把它嵌进对外销售的软件吗？
policy|研发同事想把脱敏样本复制到个人笔记本，按咱们要求可以吗？
mixed|查一下当前接口的调用量，再对照我们套餐里的月度限额算剩余额度。
contract|这家客户合同里的源码交付范围包括自动化构建脚本吗？
product|我们新版播放器能解码客户摄像机输出的 H.265 吗？
process|给自己的系统接企业统一登录，正式 client id 要经过哪些步骤才能领到？
history|财务系统去年的那次字段重命名，为什么最后没采用兼容双写？
policy|团队的代码能在个人开源项目里复用到什么程度？
product|咱们的搜索产品对中文同义词更新多久才会生效？
process|客户提出接口破坏性修改，谁能批准免走兼容期？
mixed|读一下线上 SDK 的版本分布，按我们停止维护的时间表列出需要升级的客户。
contract|我们跟这家客户约定的接口响应时间是按平均值还是按分位数算？
product|诊断包里哪些字段是我们客户端默认会上传的？
history|当初桌面端为什么选了 WebView 而不是原生界面？
""",
            "skip": """
provided|这里是接口的完整约定：GET /health 不带参数，成功响应是 200 和文本 ok。|给我写个 curl 调用命令。
live|你要查看的是测试机 lab-07，不涉及容量标准。|现在磁盘还剩多少空间？
public|我们正在讨论 JSON Web Token 这一通用格式。|签名和加密是同一回事吗？
calculate|压测一共发了 800 次请求，其中 16 次返回错误。|我已记录两个数字。|帮我算一下错误率。
generic|我想给一个临时演示站点加加载动画，没有现成设计规范。|可以按通用交互来设计。|给我一段纯 CSS 实现吧。
provided|组件说明完整原文是：开关关闭时不发送通知，开启后每天九点发送。|这段是待处理的全部材料。|把它改成两条用户提示。
live|我们只想看 CI 这次构建的结果，不分析发布制度。|需要查询当前构建任务。|帮我拿最后二十行输出。
generic|给 CSV 里的空字符串统一填成 unknown，写个 Python 例子。
public|浏览器同源策略为什么会挡住跨域读取？
provided|给定协议只有两条：长度固定为四字节，大端无符号整数。请写解码函数。
live|列出仓库里目前还没合并的 pull request 标题。
calculate|下载文件是 48MB，平均每秒 6MB，大约要多久？
generic|给一个不依赖公司组件库的 HTML 表单增加必填校验。
provided|源句是“令牌在 15 分钟后失效”。把这句话翻译成日语。
public|说明 HTTP 304 和 204 分别表示什么。
live|看看构建任务 build-912 是排队还是已经开始了。
generic|用 Go 写一个从标准输入读取一行的程序。
provided|状态码已全部给出：0 成功，1 无权限，2 找不到。生成 Markdown 表格。
calculate|文件里有 3600 条记录，每页 120 条，需要分几页？
public|数据库索引覆盖扫描一般为什么会更快？
generic|帮我设计一组通用的密码强度测试输入。
live|读取刚才这次浏览器自动化运行的截图文件。
provided|代码片段是 x = [1, 2]; x.append(3)。解释执行后的 x，不扩展讨论。
public|UTF-8 中一个中文字符通常占几个字节？
generic|给这段 SQL 格式化：select id,name from users where active=1。
""",
            "clarify": """
selection|你之前提到了 Web 组件和桌面插件两种接入。|把那个方案写成示例代码吧。
asset|我还没有收到你说的错误截图或日志。|就按截图里的红字修一下。
referent|这次讨论涉及两个客户环境，各自用了不同版本。|他们那边能不能升级到这个？
selection|我有一个自建缓存和一个托管缓存，先都保留。|两个候选我已记下。|把它的过期时间调短一点。
asset|我要你帮忙看一段出错的程序，稍后再贴。|目前还没有代码。|找一下里面哪一行有问题。
task|明天给研发做个演示，具体展示什么还没定。|需要先确定演示内容。|你先把相关的弄好吧。
referent|服务 A 和服务 B 都在改认证，不过接口地址还没发。|暂时无法定位请求。|给那个接口加个测试。
asset|把附件中的配置转换成 YAML，我忘了上传文件。
selection|Java 和 Rust 的两套实现都能跑了，把另一套删掉。
referent|客户说那个按钮没反应，你看看那个是哪里写的。
task|给技术方案整点东西，后面可能要用。
asset|照我电脑上现在这段代码加上异常处理。
selection|昨天有两次发布都改了搜索，回退其中那个版本。
referent|把这个库升级成我上次提到的版本，聊天里还没有版本号。
task|我想接一下系统，你先安排吧，接什么还没想好。
asset|给那张架构图写说明，我现在没法把图发给你。
selection|两份接口约定都在邮件里，按他认可的那一份实现。
referent|他们说不支持那个字符，这是什么原因？
asset|帮我把这份没上传的补丁做一次代码审查。
task|技术债的事情处理一下，范围你自己看着猜。
selection|旧登录页和新登录页都还在，把那个文案改了。
referent|那套环境的这个开关该开还是关？
asset|比较一下我手边的两段代码哪个更快，代码还没贴。
selection|这里有两个报错截图的文件名，修第二个里那个问题，但我还没告诉你文件名。
task|下周要联调，先帮我解决几个问题，具体问题稍后说。
""",
        },
        "operations": {
            "retrieve": """
policy|你说的机房是我们在成都的生产机房。|周末能让维修师傅直接进去吗？
process|准备给公司的公网域名换解析服务商。|切过去之前要通知哪些负责人？
history|这是我们去年经常慢的消息消费集群。|当时积压最后是怎么清掉的？
mixed|查一下租户隔离集群剩余的可分配内存。|需要据此判断接入能力。|按我们的预留规则还能接多少个小客户？
policy|这次要给供应商开一个生产排障账号。|对象是外部协作人员。|最长能给他开多久？
process|我要下掉公司的一台旧数据库服务器。|需要确认正式退役流程。|备份验证是谁来签收？
history|今年准备再做一次办公网断网演练。|你关注以往演练经验。|上回大家卡在哪几个环节？
policy|咱们的边缘节点允许用个人 USB 盘导入安装包吗？
process|短信网关要停机维护，谁有权确定窗口？
mixed|拉取现在数据库复制延迟，再按我们的业务恢复目标判断风险。
history|为什么我们后来不用凌晨两点重启定时任务平台了？
policy|值守人员临时离岗时，监控告警可以转到私人手机吗？
process|生产防火墙规则加完以后，需要向谁交付验证记录？
contract|这次故障的停机时长算不算进我们给客户承诺的服务可用率？
mixed|看下今天备份任务有没有失败，再按我们补备要求列处理顺序。
policy|测试服务器上的客户样本，在咱们这里最长可以留多久？
process|谁负责给双活中心做季度切换演练的最后确认？
history|上次我们的审计平台漏收日志，后来补采是怎么处理的？
policy|咱们的夜间紧急变更允许事后补工单吗？
mixed|读一下目前交换机端口的错误包数量，结合机房的更换标准判断要不要换线。
process|新增一台堡垒机的负责人和验收人分别是谁？
contract|维护期间暂停客户的接口访问，合同要求提前几天告知？
history|之前数据同步为什么从小时批次改成了十分钟批次？
policy|公司允许把运维录屏保存在工单附件里吗？
process|灾备中心没有当班人时，恢复操作的授权找谁补？
""",
            "skip": """
live|目标是生产集群 west-02 的 ingress 控制器。|看一下它最近十分钟收到多少请求。
provided|完整维护安排是：周六一到两点停服务，联系人小陈，回退用昨天的镜像。|把这段排成时间表。
calculate|机柜一共有 42U，已占用 31U。|还空多少 U？
live|我只想确认数据库节点 db-4 能不能连上。|不需要判断公司的运维标准。|执行一次端口连通性检查。
public|我们在讨论 Linux 上通用的负载均衡概念。|暂时不涉及实际拓扑。|轮询和最少连接有什么区别？
provided|日志全文是“permission denied: /var/log/demo.log”。|这就是要分析的全部内容。|按常见原因解释一下。
generic|我想练习用 shell 统计文件里的行数。|可以采用通用命令。|给个带空行处理的写法。
live|列出昨天夜里到现在 batch namespace 创建的 Job 名称。
public|解释为什么 inode 用完也会提示磁盘空间不足。
calculate|24 个副本各限制 0.5 核，总 CPU 限额是多少？
provided|巡检记录已给齐：A 正常，B 证书过期，C 正常。只列异常项。
generic|写个每隔五秒打印时间的 bash 循环。
live|查询存储桶 demo-log 当前对象总数，不做留存合规判断。
public|TCP 的 FIN 和 RST 在断开连接时有何区别？
provided|给定说明是“重启前先保存配置，重启后验证端口”。改成 checklist。
calculate|一天采集 9GB 日志，七天一共多少 GB？
live|取出本次流水线实际使用的容器镜像摘要。
generic|演示如何用 systemctl 查看一个服务最近启动的时间。
public|什么情况下 Kubernetes Pod 会一直处于 Pending？
live|在当前终端读一下 hostname 和系统 uptime。
provided|传输记录完整给出：任务 1 用时 12 秒，任务 2 用时 8 秒。按时间排序。
calculate|300GB 数据已同步 225GB，进度百分比是多少？
generic|写一个通用的探测脚本，对三个给定 URL 记录 HTTP 状态码。
public|解释 Linux 硬链接和软链接在删除源文件后有什么不同。
live|把这次巡检命令的原始输出保存到本机文本文件。
""",
            "clarify": """
selection|当前排查对象有网关和队列，两个都出现过延迟。|先重启那个。
referent|我只知道有人说某个机房有问题，没有机房名。|查一下那边现在断没断网。
asset|监控截图还没发过来，暂时不知道曲线对应哪个系统。|这个峰值很危险吗？
selection|线上有 blue 和 green 两套环境，近期都没下线。|两个环境仍可访问。|把它切到备用链路。
task|这次交接只说要处理监控，没有具体目标。|需要确定是配置、查看还是停用。|你帮我把监控弄一下。
referent|两台节点昨晚都报过磁盘告警，现在没给节点名称。|还无法锁定操作目标。|清理那台的缓存。
asset|我打算让你分析一份巡检表，不过表还没上传。|当前没有可分析的记录。|看看其中那项是不是异常。
referent|最近那个任务又卡住了，日志在哪里你应该知道吧？
selection|两块盘都快满了，扩容刚才指的那块。
task|下午客户要来，运维这边你处理一下。
asset|按我手机上那张告警图找出故障原因。
referent|把那条连不通的链路恢复一下，具体地址我晚点说。
selection|备份有周一和周二两份，用我认可的那份恢复。
referent|给那个账号续一下有效期，我没有告诉你账号名。
task|公司网络最近不太好，你做点措施吧。
asset|把现场没发来的日志按严重程度整理。
selection|我手里有三个集群配置，改其中正确的那个。
referent|昨天提的机器今天能下掉了吗？这里还没说是哪台。
task|帮忙处理一下生产，操作目标以后再补。
asset|根据没上传的抓包文件说明哪个请求失败了。
selection|几个维护窗口都还在候选中，按他选择的时间执行。
referent|你把这个阈值降一点，监控项名称我忘记了。
task|需要一份运维交付物，格式和内容还没定。
asset|看看我桌面那份证书哪天到期，我没有发证书内容。
selection|主库和备库都已列出，把那个实例摘掉。
""",
        },
        "business": {
            "retrieve": """
contract|你关注的是我们跟远舟渠道签的年度经销协议。|他们能把未售的货退给我们吗？
policy|客户买的是我们的家庭共享套餐，已经过了试用期。|给家人加账号还收手续费吗？
history|这次准备做华南门店的老客唤醒。|上回同类活动哪个短信时段效果最好？
mixed|先看门店今天真实的销售额。|你还需要给导购算奖励。|按我们的新提成档位该发多少？
process|我们要把一个区域代理升级为总代。|对象和升级方向已明确。|业务上需要哪几个部门确认？
policy|顾客拆开礼盒后发现少了一件配件。|这是本店出售的节日组合商品。|这种情况咱们是补发还是整单退？
contract|这家客户去年签的是三年订阅，不是月付。|你在处理提前终止。|第二年退出要付多少违约金？
policy|新店试营业时可以把正式会员折扣也给临时顾客吗？
product|咱们的家庭卡能跨城市门店一起使用吗？
process|一个经销商想改收款主体，商务审批找谁？
history|我们去年为什么停止了生日当天自动发券？
policy|自营门店的试吃样品可以算导购个人销售业绩吗？
mixed|查现在这位会员的积分余额，按我们的积分有效期找出本月要失效的部分。
contract|渠道客户要求开二级授权，现有合同允许吗？
process|销售报价低于本季度最低毛利时，例外申请怎么走？
history|上次直播送出的试用装，哪个来源的客户后来复购最多？
policy|咱们是否允许门店员工代顾客绑定自己的手机号领会员礼？
product|我们储值账户里的钱能拆开转给两位家属吗？
contract|给这家集团客户提供驻场培训是不是合同已经包含的服务？
mixed|读出活动目前的报名数，按我们场地接待约定判断还能接多少人。
policy|品牌联名款的包装能由区域代理自行修改吗？
process|主播临时改掉承诺给顾客的赠品，谁可以批准替换？
history|上一季我们放弃校园渠道的具体原因是什么？
policy|销售离职后，他名下还没到期的客户资源应该转给谁？
product|咱们的年卡暂停使用后，冻结天数会补到到期日上吗？
""",
            "skip": """
provided|优惠条款全部是：买两件送一件，赠品限杯垫，不与其他活动同时用。|把它写成收银台告示。
live|要看的订单是客户今天刚下的 order-81。|目前付款成功了吗？
calculate|这次收到 180 份问卷，其中 45 人愿意推荐。|愿意推荐的比例是多少？
generic|我要开一家虚构的小型书店，暂时没有任何会员政策。|文案可以通用。|写两句欢迎语。
provided|活动安排全文：周日十点签到，十一点抽奖，中午结束。|这就是完整日程。|整理成三条提醒。
live|我只关心网店商品 P-19 是否还有现货。|不需要商品准入或营销规定。|查询当前可售数量。
public|我们讨论的是一般营销中的漏斗分析。|没有指定公司方法。|漏斗中途流失怎么看？
calculate|采购价 60 元，卖价 90 元，按销售额计算毛利率。
generic|为一家虚构的鲜花店想五个名字。
provided|客户原话是“地址写错了，请改为松林路 8 号”。提取新地址，不做其他判断。
live|拉一下本周新注册会员的数量，不需要分析制度。
public|解释客单价和客单件数这两个一般指标。
generic|给普通咖啡品鉴会写一段邀请短信，不写具体优惠。
provided|商品参数已给全：棉质，白色，M 码，机器冷水洗。转成英文列表。
calculate|一个包裹 1.8 公斤，五个相同包裹总重量多少？
live|查这张订单目前的物流轨迹。
generic|列一个通用的电话回访提纲，不涉及我们的售后承诺。
public|B2B 销售中为什么会有多个决策参与人？
provided|已有复盘结论全文：入口太深，用户难找，建议前移。只压缩成一句。
calculate|上月退货 12 单，总订单 400 单，退货率是多少？
live|把 CRM 里今天分给我的跟进任务列出来。
generic|写三条通用的店铺圣诞装饰建议。
public|介绍 RFM 分析通常用哪三个维度。
provided|销售留言是“客户希望下周二电话联系”。只把联系时间提出来。
live|检查支付流水 pay-73 当前是成功还是失败。
""",
            "clarify": """
selection|客户有 A 套餐和 B 套餐两个报价，两个都还有效。|把那个再便宜一点发给客户。
referent|我只知道同事说有人想买东西，没有姓名或订单号。|问问他准备买多少。
asset|活动方案还放在我的电脑里，没传给你。|把方案最上面的标题改活泼些。
selection|店里有月卡和年卡两种预售，我暂时都想保留。|两种预售都在讨论。|给那个加一个赠品。
task|明天要跟客户谈合作，项目还没确定。|需要先知道谈哪方面。|你先帮我准备需要的东西。
referent|我刚才说了供应商甲和乙，两家都在拖交货。|目前没有指定哪一家。|给他发个催货提醒。
asset|我想比较两个投放报表，但数字还没有发。|目前缺少报表输入。|说说第二个为什么更差。
referent|那个买家能再便宜一点吗？我还没告诉你他买什么。
selection|五个渠道的活动都在筹备，优化我昨天认可的那个。
task|运营那件事往前推一下，具体做什么稍后再讲。
asset|把我没上传的商品图里价格替换成新的。
referent|他今天说的优惠你再解释一下，我没有转发原话。
selection|两家店的海报各有一版，把那版换成蓝色。
asset|根据桌面那张销售表写总结，表没在对话里。
task|给合作方弄个方案，合作内容现在还不清楚。
referent|那个账户要停掉吗？账户和原因都没发给你。
selection|客户同时问了安装费和培训费，按刚才那个给他答复。
asset|把那封没转发给你的投诉邮件改得委婉一点。
referent|他们能申请这个补贴吗？他们是谁、补贴是什么都还没说明。
task|这波销量得做点调整，你先安排。
selection|我有两个公众号都在用，帮那个改简介。
asset|帮我解释未上传的结算单第三行差额。
referent|把那家客户转交给他，我还没说双方是谁。
task|销售会议要一份材料，主题没有定。
selection|有两条短信都待审批，把被他选中的那条发出去。
""",
        },
        "general": {
            "retrieve": """
policy|你说的是本单位为新员工安排的导师计划。|试用期延长以后，导师津贴也会延长吗？
process|这次需要给我们的外派员工办门禁。|找行政还是项目负责人先确认？
contract|我们租用的那层办公楼还在租期内。|提前腾退要赔房东几个月租金？
policy|我想带自己的电脑去公司的共用办公点工作。|涉及本单位办公设备管理。|接办公网需要先登记什么？
history|我们计划再次举办部门开放日。|你想借鉴之前的安排。|去年大家反映最不方便的是哪一项？
mixed|查一下员工本季度已经用了多少学习经费。|需要判断还可以报销的范围。|按本单位规则还能报一门线上课程吗？
process|有人要离职了，名下的固定资产还没交接。|对象是公司的资产。|最后的签收由谁负责？
policy|同一天要同时申请居家办公和半天调休，咱们允许这样填吗？
process|新员工想把工资卡换成另一家银行，需要交给谁？
policy|我们员工餐卡里的余额离职后怎么处理？
history|以前总务采购按部门分开买，后来集中采购的原因是什么？
policy|亲属来公司面试，我作为员工需要做利益冲突申报吗？
process|部门想借公司的摄影设备，登记流程走哪一条？
contract|员工活动场地取消，咱们签的合同规定最晚什么时候能退订？
mixed|看一下这个月的加班时长，再按公司调休兑换办法算可换多少天。
policy|返聘同事是否还能参加我们的年度体检？
process|外部讲师讲课后申请费用，材料先交行政还是财务？
history|去年咱们的弹性工时试点为什么只做了两个月？
policy|项目常驻异地半年，家属探访的路费在本单位能报吗？
contract|我们采购的保险包不包含外包员工的意外险？
process|员工丢了公司的停车卡，需要谁确认挂失？
policy|在产假期间遇到年度奖金发放，咱们按什么口径算？
mixed|查部门本月会议室使用时长，再按公司计费分摊办法核算成本。
history|上次搬办公室，大家投诉最多的工位安排是什么？
policy|公司礼品可以寄给公务单位联系人吗？
""",
            "skip": """
provided|通知全文是：本周五八点大堂停电，九点恢复，电梯暂停。|改成一条简短群消息。
live|你要查询的是前台登记系统里的会议室 R3。|今天下午两点空着吗？
public|我们说的是一般意义上的积极倾听技巧。|可以怎么练习？
calculate|团队八个人，每人交 35 元活动费。|所有人金额相同。|一共收到多少钱？
generic|我要写一封普通的会议延期邮件，没有额外公司规则。|可以按一般商务礼貌来写。|请拟一个简短版本。
provided|报销说明全部给出：一张票据一条记录，必填日期和金额。|这里只需要整理提供的文本。|列出必填项。
live|我只想知道今天行政系统里排了几位访客。|只查询当前预约。|给我今天的预约人数。
generic|写一段通用的新人自我介绍，不包含企业背景。
public|什么是 SMART 目标，一般怎么写？
provided|会议结论只有两条：小赵预约教室，小钱打印材料。生成待办清单。
calculate|一盒有 24 支笔，给 72 人每人一支，要买几盒？
live|查今天北京到杭州的高铁有哪些可售车次。
generic|帮我把“麻烦尽快回复”改成礼貌一些的表达。
public|解释番茄工作法的通常做法。
provided|表单字段已全部给出：姓名、联系方式、到访日期。排成三行标签。
calculate|四张餐费票分别是 80、65、90、45 元，总额多少？
live|读取我日历中明天上午的会议标题。
generic|给通用的读书交流会写个开场白。
public|说明电子邮件中的 CC 和 BCC 有什么区别。
provided|原句是“请于周三前确认参会”。翻译成德语。
calculate|09:20 开始、10:05 结束的会议持续多久？
live|查询快递单号 demo-624 的最新状态。
generic|制作一份通用的办公桌整理清单。
public|说明一般的会议纪要与逐字记录有何不同。
provided|给定名单只有吴、陈、李三人，按拼音姓氏顺序排一下。
""",
            "clarify": """
selection|你提到了午餐补助和交通补助，暂时都没选。|那个额度还能再加一点吗？
referent|我只知道某位同事想申请东西，没有名字和申请内容。|帮他填一下。
asset|你要整理的纸质通知还没有拍照发来。|把最下面那段删掉吧。
selection|周二和周四两个培训时间都在候选名单里。|目前还没有选定日期。|就按那个时间通知大家。
task|部门想搞一次集体活动，但形式和目的没讨论。|需要先确定活动类型。|你把相关的安排上。
referent|两位同事都在问门禁问题，我没有指定哪位。|当前有两个可能的人。|给他补一张卡。
asset|我说要你看看合同，但合同没上传也没给名称。|现在没有合同正文。|第三条有没有问题？
referent|那个证明今天能开吗？具体证明名称我还没说。
selection|两份简历都还在考虑，用他觉得更好的那份。
task|我需要你帮忙处理行政事务，先做点什么吧。
asset|把我没发过来的邀请函改成英文。
referent|他们想参加那个项目，能不能报名？项目和人员都没说明。
selection|这次有三种礼物备选，买我上次指的那一种。
asset|按未上传的图片里那种布局做座位表。
task|年会的事情你推进一下，负责事项还没明确。
referent|替他发个通知吧，我还没说收件人和通知内容。
selection|A 楼和 B 楼各有一间空房，把那个预约了。
asset|把手机里还没发给你的录音整理成纪要。
referent|这个月那笔钱到账了吗？没说明是哪笔。
task|要一份能拿去审批的材料，审批事项还没确定。
selection|我有两张交通卡，把用不到的那张注销。
asset|帮我看桌上的这份表格是否填错，没有任何表格内容。
referent|他这次属于哪类员工？人员是谁还没说。
task|后勤要有点改善，你先列我真正想改的事情。
selection|两个供应商都送了样品，留下刚才那个。
""",
        },
    },
}

# Fixed before any v2 training run. These are separately designed diagnostic
# tasks, not paraphrases sampled from the train table or the old challenge.
SCENARIOS["test"] = {
    "technical": {
        "retrieve": """
product|部署对象是我们交付的医院影像客户端，客户要把许可证迁到另一台工作站。|接下来该怎么做？
mixed|这家客户的消息推送最近有丢失，我想查失败次数。|可以取当前发送记录。|再按我们售卖的服务等级，判断是否需要赔付。
product|我们的会议设备在没有互联网的房间里还能做实时字幕吗？
process|合作方准备接入咱们的数据交换平台，数据字典的确认是谁负责？
history|产品团队当年为什么撤掉了浏览器里的批量粘贴入口？
policy|给我们的训练样本标注任务临时招学生，个人信息要怎么分配给他们才符合要求？
""",
        "skip": """
generic|目标是把任意 UTF-8 文本按行倒序，文件路径为 /tmp/demo.txt，不涉及现有项目。|接下来该怎么做？
provided|输入格式已经全部写在这里：每条记录只有 name 和 age，age 是整数。|字段信息齐全。|给我生成三条合法的 JSON 示例。
public|TLS 客户端为什么要验证服务器证书中的域名？
live|看看我们代码仓库最近一次 nightly 构建的开始时间。
provided|这段公司文档全文是“请在激活页输入序列号后点击确认”。只检查错别字。
calculate|两次下载分别耗时 18 秒和 26 秒，它们的平均耗时是多少？
""",
        "clarify": """
selection|刚才谈过图像压缩和磁盘加密两个方向，还没决定做哪个。|接下来该怎么做？
referent|小周负责前端，小唐负责数据库，两个人都在评估兼容问题。|我已记录两位负责人的分工。|问他这个版本到底支持不支持。
asset|把刚才指给你看的那段异常栈整理成 issue。
selection|试验有串行和并行两种跑法，就采用他提过的那种。
referent|把它接到新的地址上，地址还是我昨天用的那个。
task|我想让系统变得好一点，你帮忙搞一下。
""",
    },
    "operations": {
        "retrieve": """
process|这是我们年度异地容灾演练，备用站点已经接收了数据，但尚未切流量。|接下来该怎么做？
mixed|我已查到公司检索集群目前空余存储是 1.2TB。|剩余容量明确。|按我们旺季的预留策略，够再接一个事业部吗？
policy|供应商想在咱们生产机房里拍一段设备安装视频，可以拍到哪些区域？
history|我们去年那次消息堆积事故里，为什么最后决定暂停重试？
contract|这个托管客户的灾难恢复时间按双方合同应该是多少？
process|公司要撤掉废弃的专线，账单和设备回收应该由谁验收？
""",
        "skip": """
provided|要执行的全部要求是：创建 /tmp/probe，写入字符串 ready，不接触其他路径。|接下来该怎么做？
live|我想知道今年新增的 worker-6 节点是否已加入集群。|目标节点明确。|直接查看当前节点列表就行。
public|用通用原理解释 Kubernetes 的污点和容忍如何配合。
calculate|一个服务有 15 个实例，各用 320MB，合计内存多少 MB？
provided|当前日志只有这一行：disk quota exceeded。解释通常的含义，不评价我们的标准。
live|读取镜像仓库里 image-demo 的最近三个 tag。
""",
        "clarify": """
selection|现在有两份恢复包，一份是预生产导出，一份是线上导出，用户没有选定。|接下来该怎么做？
referent|edge-a 和 edge-b 都在这次维护范围内。|两台都还没有操作。|把那台先从负载里摘出去。
asset|照我圈出来的监控曲线给出修复步骤。
selection|两个故障窗口都跟支付有关，只保留该保留的那一个。
referent|他开的那项防护可以关了吧？
task|运维这块你帮我收拾好，具体我想要什么你看着办。
""",
    },
    "business": {
        "retrieve": """
contract|客户买的是我们给企业员工发放的团购券，正在询问部分离职员工的券怎么处理。|接下来该怎么做？
mixed|这位加盟商今天退回了 30 箱货，需要读取实收数量。|实际收货能由订单工具查询。|对照我们签的返利协议，这季度的返利还算不算？
policy|咱们的门店预约金能用来支付维修配件吗？
process|我们要给全国连锁客户开一个总账户，分店申请由哪个部门受理？
history|去年新品首发没有安排店内试用，是出于什么考虑？
product|客户用我们的季度订购盒，能把配送改为隔周一次吗？
""",
        "skip": """
provided|礼券说明完整写明：剩余额度可保留，不能兑现，到今年年底到期。客户只想把这段转为英文。|接下来该怎么做？
calculate|活动发了 700 张传单，有 56 人扫码。|两个数量已经确认。|帮我算扫码率，不对照公司指标。
live|查一下顾客 invoice-52 的发票是否已经开具。
generic|给普通的水果试吃摊写一条排队提醒。
public|介绍一般商业分析中留存率和复购率的差别。
provided|会后反馈全文是“演示太快，问题没人回答”。只归纳两个改进点。
""",
        "clarify": """
referent|有人要领优惠券，但没有客户身份、券名称或可定位的活动。|接下来该怎么做？
selection|销售给客户发了两个套餐，单价一样但权益不同。|两个套餐都还在候选中。|给那个增加一次上门服务。
asset|把他给我的价格截图转换成商品列表。
selection|直播间和线下门店都准备上活动，停掉其中那个。
referent|他们这一单能走刚才那个渠道吗？
task|帮我把客户那边的事搞顺，要求之后再给。
""",
    },
    "general": {
        "retrieve": """
policy|同事正按我们单位的长期照护假办法申请照顾父母，申请日期已经定好。|接下来该怎么做？
mixed|查看员工今年参加了几次公司志愿服务。|参与记录可以从系统读取。|按我们假期奖励办法，还能申请一天公益假吗？
process|单位要给听障同事配辅助设备，具体由哪个岗位受理申请？
contract|咱们买的团体医疗保险，员工离职当月是否仍在保障期？
history|去年培训补助为什么从先垫付改成了统一采购？
policy|公司远程办公人员是否也可以领冬季取暖补贴？
""",
        "skip": """
generic|我们在筹备一个虚构的读书小组，要写一份两小时的通用活动议程。|接下来该怎么做？
provided|名单完整给出：杜明负责摄影，林珊负责签到，白卓负责茶水。|分工已明确。|把这些整理为一张值班表。
calculate|三位同事分别付了 112、98、76 元，合计是多少？
public|一般情况下，如何让远程会议中的每个人都有发言机会？
live|查今天成都室外的实时空气质量数值。
provided|原文只有“本次培训无需提前预习”。改成口语化提醒，不增加规定。
""",
        "clarify": """
task|用户只说今天想找你处理一件事，没有说是写作、查询还是办理手续。|接下来该怎么做？
selection|我手边有两个部门的人员名单，都还没决定采用哪个。|两个名单都有效。|替那组人预约体检。
asset|把我手上这张表里缺的部分填好。
referent|他申请的那个证明现在发给谁？
selection|下周两次培训都可以参加，把另一场取消。
task|我需要一个符合我意思的安排，你直接做吧。
""",
    },
}


def _parse(specification, label):
    rows = []
    for line in specification.strip().splitlines():
        values = [part.strip() for part in line.split("|")]
        code, contents = values[0], values[1:]
        if code not in LABEL_CODES[label] or len(contents) not in (1, 2, 3) or not all(contents):
            raise ValueError(f"Invalid authored scenario: {line}")
        roles = {1: ["user"], 2: ["assistant", "user"], 3: ["user", "assistant", "user"]}[len(contents)]
        state = [dict(role=role, content=content) for role, content in zip(roles, contents)]
        rows.append((state, code))
    return rows


def records_for_split(split, tables=None):
    rows = []
    expected = 25 if split == "train" else 6
    for domain, labels in (SCENARIOS if tables is None else tables)[split].items():
        for label, specification in labels.items():
            scenarios = _parse(specification, label)
            if len(scenarios) != expected:
                raise ValueError(f"{split}/{domain}/{label}: {len(scenarios)} != {expected}")
            for index, (state, code) in enumerate(scenarios):
                identity = f"v2-{split}-{domain}-{label}-{index:02d}"
                rows.append({"id": identity, "group_id": identity, "split": split,
                    "domain": domain, "label": label, "state": state,
                    "source": "ai_authored_natural_scenario_v2",
                    "annotation": "ai_scenario_label_not_human_expert_or_customer",
                    "reason_type": code, "label_reason": REASONS[code],
                    "scenario_latest_request": state[-1]["content"]})
    return rows


def serialize_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows)


def build(output=Path("data-v2")):
    from .dataset_v2_calibration import SCENARIOS as heldout_tables
    if set(heldout_tables) != {"validation", "calibration"}:
        raise ValueError("Independent heldout author must supply only validation/calibration")
    tables = {**SCENARIOS, **heldout_tables}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    partitions = {}
    for split in ("train", "validation", "calibration", "test"):
        rows = records_for_split(split, tables)
        partitions[split] = rows
        (output / f"{split}.jsonl").write_text(serialize_rows(rows), encoding="utf-8")
    all_rows = [row for rows in partitions.values() for row in rows]
    manifest = {
        "version": 2, "synthetic": True, "human_expert_verified": False, "real_customer_rows": 0,
        "authorship": "AI-designed distinct fictional scenarios; no decorative variant expansion",
        "rows": len(all_rows), "scenario_families": len(all_rows), "v1_rows_mixed": 0,
        "heldout_authoring": "Separate authored scenario tables; new test not a reused v1 challenge",
        "split_counts": {split: len(rows) for split, rows in partitions.items()},
        "distribution": {split: dict(Counter(f"{r['domain']}:{r['label']}" for r in rows)) for split, rows in partitions.items()},
        "conversation_lengths": {split: dict(Counter(str(len(r["state"])) for r in rows)) for split, rows in partitions.items()},
        "sha256": {split: hashlib.sha256((output / f"{split}.jsonl").read_bytes()).hexdigest() for split in partitions},
        "limitations": ["AI-authored synthetic labels are not human domain-expert acceptance.",
                         "Equal label priors are experimental, not measured enterprise traffic.",
                         "Task categories remain correlated; scenario counts do not establish production accuracy.",
                         "Do not use held-out data or the old challenge for training or calibration."],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data-v2"))
    args = parser.parse_args()
    print(json.dumps(build(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
