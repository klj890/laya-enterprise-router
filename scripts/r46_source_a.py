"""Freeze or verify the separately authored synthetic R46 source A."""

import argparse
import hashlib
import json
import re
from calendar import monthrange
from collections import Counter
from pathlib import Path
from random import Random
from unicodedata import normalize

DESTINATION = Path(__file__).resolve().parents[1] / "reports/evidence/r46/A.jsonl"

OBJECT = {
    "technical": """
ws|抄表流 WS 接入|质检回传 WS 接入|单连接订阅上限|48 路
mux|青驼媒体拼接器|鹤桥字幕拼接器|处理线程最低配置|6 线程
queue|页图预览队列|合同 OCR 队列|毒消息迁移次数|3 次
index|夜航轨迹索引|货笺版次索引|段合并触发数|9 段
cache|房间元数据缓存|讲话人指纹缓存|缺项标记保留期|17 分钟
lsp|霜竹桌面客户端|云拍制图插件|补全结果显示上限|24 条
gc|银谷配额账本|杉木交接账本|墓碑清扫间隔|43 小时
buffer|单轨包体缓冲器|同传字幕缓冲器|水位触发阈值|72%
diff|色票比对组件|图章比对组件|预览差分上限|120 层
sign|檐瓦报表验签|桦石证书验签|验签容差|21 秒
zip|胡桃取件归档器|葫芦影集归档器|拆分卷大小|760 MiB
retry|杉鸢抄表回调|丘壑工单回调|最短退避时间|1.6 秒
file|路线草图上传端点|镜片质检上传端点|每请求文件上限|11 个
jpeg|晴栈电邮缩略图|雨阶看板缩略图|输出 JPEG 质量|82
proto|桥榫装车指令帧|青橡领料指令帧|最长有效载荷|360 B
clock|楼宇门磁校时端|仓窗光栅校时端|最大校时步长|140 毫秒
""",
    "ops": """
door|鹤角机房东侧门机|竹汀冷通道门机|保养等候时限|32 分钟
ups|天井 UPS 三柜|橘楼 UPS 一柜|离线巡检间隔|19 天
seat|泉港夜班控制台|都亭夜班控制台|值守信息刷新间隔|26 分钟
truck|风铃站巡检车|紫栎站抢险车|备用启动次数|8 次
ice|霜塔冷库除冰盘|木杓展柜除冰盘|预热提前量|16 分钟
gas|南篱灶间燃气表|细渠实验集气表|巡访频率|每 47 天一次
beam|羚岭桥面测距头|蓝敞走道测距头|保护罩更换期|29 周
cargo|白瓷发货线|彩木拼装线|封装前缓存槽数|12 槽
sewer|东坎雨井|笙池地库集水槽|人工抽水启动水位|61 厘米
handover|山门巡夜组|河拐晨巡组|书面交班保留期|18 天
elevator|枣庭货梯底坑|巷湾餐梯底坑|巡查预留时间|14 分钟
mat|鹭庭客梯防尘垫|鹌岛机房绝缘垫|备件安全库存|13 张
radio|越松监工电台|眉泉入场电台|现地备电量|7 块
pump|南坛排风滤组|梧井补风滤组|抽检数量|5 片
meter|葵墅东区蒸汽表|紫坡西区蒸汽表|抄表容忍偏差|0.7%
antenna|半峰库顶收讯天线|临溪调度楼天线|测距安全边界|9 米
""",
    "business": """
credit|青泥器材堂|坡杉陈列屋|预付款比例|13%
renew|虞舟冷藏订阅|舟孔图稿订阅|续约意向确认截止|到期前 17 天
return|帘塔灯具租约|梁谷雨棚租约|退件运费上限|84 元
tax|溪轮自取订单|沙柳到店订单|折扣返还金额|37 元
quote|轻雁巡展报价单|绿锚运标报价单|报价有效期|23 日
phase|燕台布展委托|鹤桐摄像委托|第二期结算比例|27%
gate|苔线箱包维修|银霁托架维修|配件费免审批上限|164 元
pay|玉汀工服团购|地棉纪念毯团购|每单预订量|33 件
public|窗树木刻代售|瓦成剪纸代售|履约保证金|720 元
agent|虹庭晨游经销组|窄塔远行经销组|基础返佣|4.8%
free|玉沙创客体验券|雾岸旧书换购券|单笔使用张数|2 张
points|梭鹿器皿积分|扁鹊花盆积分|兑换起始积分|540 分
term|柏桥摄影楼面合作|泥木陶器窗口合作|试营期|44 天
slots|浆果主题展销|塘扇夏至展销|免场租展位|15 席
split|软竹联名价签|风柿节庆礼盒|首批分销商数|9 家
rebate|鹊南社区水站|夜棠书屋筹设|兑现手续费补贴|58 元
""",
    "admin": """
badge|澄梧双日访客牌|飞雀施工领班牌|证卡押金|26 元
rooms|彩楹洽商一室|楠风档案检索室|连续占用上限|75 分钟
travel|映湖培训出行申请|芦塘展演出行申请|提前提交要求|7 个工作日
stationery|木章制卡夹|星交导览文件夹|领取数量上限|6 只
notify|墨顶义诊召集通知|灰岭排练确认通知|撤回开放期|31 分钟
record|澈径活动入场清册|米瓷图书借还清册|纸本存档期|14 个月
milk|园罗哺乳区冰箱|密柜药材样本冰箱|清理公示期|4 天
key|蜂栏茶水间备用钥匙|水蕉文印间备用钥匙|借出时限|3 小时
stamp|镜台协会圆章|蚕坂劳务函签章|外借前登记时限|8 小时
cab|浮萍内勤夜归车|砂鹤活动撤场车|单程报销上限|92 元
kiosk|长晒场饮品机|短筒屋简餐柜|运营点位月费|216 元
bus|翠坡演练通勤车|大槐研讨班校车|满员人数|28 人
shelf|白崖剧服寄物柜|岔路共享雨伞柜|滞留物处理期|12 天
training|小釉社团新人讲堂|长叶照护基础练习|每周报名限额|25 人
subsidy|流枫驻场手语服务|霞岸运动协助服务|半天补贴|110 元
fixture|杏簇快递临时架|潮楠会场义卖桌|每日开放时段|07:40–16:20
""",
}
FIELD = {
    "technical": """
sip|松渠语音中转 profile|响铃保持时间|失联重邀窗口|14 秒
search|曦爪标题召回器|单词补全槽位|过滤词容器容量|25 个
sort|贝环存证流|新键整理周期|旧段回收周期|31 小时
prom|空梗渲染 exporter|采样标签总数|时间桶最大数量|36 个
ingress|茶沫贴纸内网入口|读取头部超时|写完响应超时|4 秒
video|桧木巡览推流|首次探帧包数|重连预发包数|9 包
snapshot|蓑衣齐套镜像|差异块扫描上限|软引用计数上限|57 块
serial|冰叶土壤采集器|发送起始保护间隔|接收校验等待|32 毫秒
auth|碧帆导图 SSO|用户会话空闲时长|设备核准等待期|46 分钟
webp|螺仓装标视图 WebP|绿通抖动阈值|锐度峰值限制|19
sync|藻釉读写桥|双写卡顿报警线|回放迟滞报警线|2.4 秒
decode|梧弦琴谱解析器|去重候选数|拓扑排序候选数|12 个
etl|菖鱼数据线|无效记录抽验比例|晚到记录抽验比例|13%
build|烟笋模块构建器|步骤日志行上限|工件清单记录上限|450 行
hydrate|晶芒会计草图|恢复读取字节阈值|自动扁平化字节阈值|540 KiB
pixel|枫吸印面检查器|灰阶伪影裁边宽度|局部色差分析宽度|28 像素
""",
    "ops": """
trolley|杉雨轨道转运车|重载制动距离|空载滑行考核距离|6 米
rotation|潮绵西埠轮值|临时替班确认期|夜巡签到补填期|3 小时
light|鸟尾东岗手电|常态电量检查日|泡水后复查日|第 6 日
moisture|柳骨仓门记录纸|冬季凝露警戒线|夏季吸潮关切线|63%
vent|云桨维修室|日常排风预开时长|换滤后空运行时长|21 分钟
ramp|织锦水系上坡门|水位计离地安装高|夜光刻度起点离地高|82 厘米
pack|枣芦消防袋|冬装储备量|雨天加配量|16 件
stair|北鱼库外梯|限流后最短疏散测试时长|手动闭门保持时长|9 分钟
pad|浮禾水泵房警示帖|出厂备贴份数|月巡换贴份数|27 张
level|桂笋检查井|带水顶托告警阈值|干式试蓄高度|49 厘米
doorcycle|栉泷游客廊卷门|倒行复测间隔|防夹台账复核间隔|12 天
lift|窗沙窄身升降架|保养指示灯常亮时长|调平稳定等待|48 秒
skid|碎苔分拣滑道|清理后测试最少空箱数|改道后首次试运行最多箱数|18 箱
spray|杭梳轻型喷淋臂|冬夜预热耗水上限|新阀磨合冲水上限|74 升
counter|茶寮工位计时器|离岗报表回填期限|零点巡检补录期限|16 小时
chemical|象柳展房清洗组|冲洗剂存放最高温|抹布消毒最低温|37 摄氏度
""",
    "business": """
refund|盐雀绘图讲习班|成团前退款比例|更换讲师后退款比例|68%
source|茶矢农市对接协议|推荐单转化率红线|复购单预估比例|19%
position|果梳季节书摊订单|正面价签印制额度|背面凭据印制额度|44 元
auction|墨穗年末寄卖场|流拍处理时长|买受人缴纳尾款时长|31 小时
promo|谷珊桌游体验票|首单附赠份数|跨城转赠上限|4 份
quota|斗白花摊供给协议|续单追加数量下限|过季冲销数量上限|35 盆
shipping|锦塘毛织研究包|样片外发限重|缺件重寄限重|3.6 千克
option|遥桑香衫试穿预约|同门店改期次数|跨门店变更次数|2 次
sla|兰础展览册|校对返工响应期|破损替换承诺期|17 小时
reseller|潼雁野餐壶渠道约定|冷门色库存占比下限|畅销色首采占比上限|28%
consign|辫棕冬服交换柜|寄卖起拍徽章数|续挂奖励徽章数|6 枚
batch|白葺采纹小样寄售单|样品最初报价|每批复审收费|96 元
market|虹塔拼图月卡|每周并发预约限额|每月改派次数上限|7 次
receipt|蜂照巡演赞助|验收表最晚提交日|公益联名单最早公示日|月内第 11 日
account|石尾合订邀请码|首转储值门槛|兑换纪念票门槛|214 点
discount|柳台版画复制服务|配纸费用折让|木框费用折让|12%
""",
    "admin": """
register|麦舟新编志愿团|报名表双人复核期|录取函校对期|5 个工作日
energy|窄楼文印用能表|会议机待机计费线|裁切机空转计费线|17 分钟
meal|清帆活动餐券通知|处置挂失申请期限|常规餐券退领时限|42 分钟
post|瓜簿培训讲师职责|观摩课数量底线|公益咨询数量底线|12 节
cabinet|楝织社团储物小柜|密码重置次数上限|储物期限延长次数|3 次
apply|野塔活动海报申请|宣传函审批预留|色样签核预留|8 小时
shuttle|鹿芽校址往返接驳|发车前停止登记时长|车辆故障通知时限|14 分钟
mailroom|新芥信袋交接规程|普通领件票留存期|包装破损确认单留存期|49 天
courier|半珊馆快件承运通知|夜间文件寄送上限|值班生活补贴上限|65 元
stampcount|锡台迁址手续|搬迁登记审签份数|家具入册登记份数|8 份
cleaning|杉墨职工休息阁|雨雪天湿拖遍数|维修后消毒遍数|4 遍
gear|团鱼户外社活动|帐布统一检查日期|雨衣归还日期|当月 22 日
hall|瓜藤观影厅预约|无障碍放行通道座位保留|临时工作证数量保留|11 个
teacher|竹尧社群助讲活动|现场助讲课时额度|资料整理课时额度|20 课时
medical|细麻亲子讲堂|家庭临时离场签到时限|志愿者换岗补报时限|32 分钟
archive|萝梁图纸接收入库|编号复审最大批量|归档扫描最大批量|80 页
""",
}
SCOPE = {
    "technical": """
cache|桃镜雾图缓存|高密度平面图|低密度平面图|键生命周期|29 秒
alarm|稻街订单积压提醒|紧急等级 P2|一般等级 P3|最多并发提醒数|8 条
rpc|薇堤画册裁切 RPC|区域内调用|跨区调用|幂等事件保留期|36 小时
flow|雪屋影像归档规则|初次入库对象|旧件补录对象|校验最少分片|16 片
pool|磨溪箱笺连通器|经过双栈转发|仅经 IPv6 直连|拥塞丢弃线|74%
storage|竹漏钩标停留计数|零售导入账户|批发导入账户|快照检查频次|每周 3 次
api|羊颈证件查询 API|使用游标翻页的请求|使用偏移量翻页的请求|每页记录上限|64 条
render|松绳宣传页排版器|竖排件|横排件|图框安全区宽度|15 像素
core|茴穗合图采集盒|硬件 rev C|硬件 rev D|抗抖动等待|31 毫秒
parallel|林鳞工号表翻译器|批处理路径|交互式预览路径|字典查找并发度|7
hardware|锤杉琴盒自检器|靠移动电源供电|靠外接变压器供电|禁止补采温度|44 摄氏度
auth|梭马工位登记 token|以用户证书签发|以机器证书签发|有效期|90 分钟
write|竹蓑报价单批注|使用对象存储副本|使用磁盘暂存副本|一次追加大小|180 KiB
banner|槐丝播放器页眉|浏览器内嵌|专用客户端全屏|主标截断长度|38 字
apiq|苔原服装型号解析|干运行 dry run|实际写入 apply|允许重试次数|4 次
fuse|余滩电话简报抽取|匹配产品别名的记录|匹配产品全称的记录|最大词项数|40 个
""",
    "ops": """
check|榆鼓质检坑|卸料期间|入料期间|巡逻次序有效期|13 小时
bleed|纸鹊供水桩|零度以上的值守班|零度及以下的值守班|夜间关阀前泄水量|21 升
sluice|马铃园渠闸|洪峰到来前已锁定的闸|洪峰到来后才锁定的闸|双人验位间隔|18 分钟
guard|簧篓快修棚|佩戴单耳联络器的进棚员|持双耳防噪罩的进棚员|入棚口令更新周期|9 小时
break|蕨筏摆渡通道|人工带队运送|轨道车运送|混合通行隔离标|35 米
staging|回鸽布展搬运|标记为易碎的木箱|标记为非易碎的木箱|堆放层数|3 层
heat|淡柏岗亭取暖岗|刚由室温库搬来的备机|刚由户外紧急调回的备机|送电前静置|57 分钟
incident|苜岭设备碰擦复盘|无可见瓦片裂痕的案件|能看见瓦片裂痕的案件|材料提交期限|26 小时
filter|颤芦吸尘片回收|褶纸型|金丝编织型|晾挂工位个数|11 个
scan|鹅盏灯塔抄表小程序|使用腕带读头|使用手持扫描枪|扫码失败自动封锁时长|49 秒
gate|褐篱行人摆闸|持当日工作证|持跨日驻防证|同行人员上限|4 人
grip|枣圆机械爪|夹纸质包装的货盘|夹塑料包装的货盘|夹爪压力上限|38 N
clean|帆柳实训池|有独立滤器的池区|接共用滤器的池区|冲洗时温度上限|28 摄氏度
radio|碗塘手台共用岗|进货验收班|巡楼查漏班|人工签转报修时限|37 分钟
relief|鹰角长时巡守|徒步路线|乘小车路线|后备值班人数|6 人
shift|柏瓦冻库货道|冷媒检修班段|照明检修班段|挂停机小旗的准备时间|24 分钟
""",
    "business": """
right|桔木馆茶罐订购|标注自用的企业客户|标注赞助活动的企业客户|首批补货起点|14 件
zone|萍铜剧务短租|只从门店取货|只由外车送达|归还缓冲期|3 天
bill|弯苇老顾客赠签|首次核验且无折换记录|再次核验且已有折换记录|名额占用期|37 分钟
call|絮楼新站位成交返还|负责签约的区域顾问|仅负责洽谈的区域顾问|单笔奖金|172 元
carrier|槐莓剪纸团装配送|标注周末可签收|注明只能工作日签收|延误启赔门槛|30 小时
material|菊盖帽衫代加工|订户自备帽绳|加工铺供应帽绳|材料管理费|11 元
sale|软塔散装点心搬售|付款时全额使用店券|付款时完全未用店券|可累计入账返豆|90 枚
warranty|柳螺观鸟镜售后约定|官方门店发出的订单|二手流通店发出的订单|验货替换期限|17 天
promotion|羽芋商场试饮活动|库存原味批|库存低糖批|买赠单次瓶数上限|8 瓶
rate|天簧工作坊场租|校外创意组|校内职员共用组|周五折扣|21%
label|茉角礼袋印制|印单面色标|两面都要色标|印前重打版次数|5 次
invoice|苍经露营交换展|支付时要求纸票|支付时要求电子凭证|票据后补窗口|46 天
ship|浪梳小铜件预售|预留前通过了验样|预留后才通过验样|余款到账限期|22 日
loyal|桐兽换鸟屋计划|个人工作室|尚未注册的松散小队|免费补钉数量|13 枚
fund|苇轮机具保障|仅选季度转账|仅选年度转账|首轮周转金|480 元
tax|曲栏刻版订金|由协会统一汇款|由门店逐笔卡付|订金退回手续费|6 元
""",
    "admin": """
lamp|蛾沙宿舍交接|办理入住|办理退房|夜间留灯登记时限|14 分钟
event|楠筏公园讲解报名|已持本园讲授证|首次报名未领证|现场训练时长|55 分钟
translate|星屿场馆口译安排|手语同传|电话交传|延期确认窗口|29 小时
calendar|锦萍排练楼借用|批准为固定时段|批准为一次性使用|借用记录保存期限|23 周
assessment|蒲棉护工培训|教师岗参加评测|观摩岗参加评测|最低通过点数|77 点
photo|原芩表演角活动摄影|同意刊出个人姓名|拒绝刊出个人姓名|原图留存期|13 日
safety|锌鹭巡游人员指引|现场排班志愿者|远程联络志愿者|补领标识时长|16 分钟
entry|芹塔青年室借场|只签署现场牌证的社团|以长期会签作凭据的社团|候场人数上限|32 人
assign|稻壳新柜责任分派|移动书箱领用经办岗|固定书架领用经办岗|经办交割期|4 天
pass|指松合作站台访客|需要手推样车进场|全程徒手进场|首检预约档位|16:40
quiet|蕉岭值班休息房|发生集中考试的日期|没有集中考试的日期|最早准入点|19:10
lead|芦栀社办小宴|负责端茶席面|负责撤下桌布|培训演练次数|3 次
book|卵苔匣报刊室|以个人实名借阅|以部门公号借阅|末次续借天数|20 天
sub|鳗江夜工补茶|工作结束从西门散场|工作结束从北门散场|补贴起算点|22:30
tool|落绦后勤摄影组|以借来的相机交片|以自有相机交片|备份完成限期|18 小时
leave|朱鳞排班室请休表|连休申请|间隔休申请|待批可撤回期限|46 分钟
""",
}
TIME = {
    "technical": """
api|星籽观展小程序|单账号访问额度|64 次|2025-02|2026-04
replay|纱沫舞台指令回放|离线回看最大帧缩短率|24%|2026-01|2026-09
snapshot|泥丘小票校验侧车|快照并行任务数|13 项|2024-03|2024-11
pixel|菱纬茶灯透明图标|圆角细化级数|5 级|2025-06|2025-07
ring|花帆异步交换回调|灰度重试等待秒数|29 秒|2025-08|2026-12
model|矮檐配方检索|过期别名重收时限|46 小时|2024-09|2025-04
test|乌羽灯扣回归挂件|慢测试免放行线|16 分钟|2025-10|2026-05
print|顺竹文件预览打印|空白页丢弃阈值|97%|2025-05|2026-02
doc|暗禾本地词典服务|术语栏扫描宽度|11 字|2024-06|2026-08
docx|葡苗抽查 DOCX|脚注计数触发归档|39 项|2025-01|2026-06
ssh|古釉画室私有跳板|无窗口转发重启窗口|21 秒|2025-12|2026-11
zip|半榔售后附件下载|按下载次数归拢片数|38 份|2024-02|2026-10
sprite|霁篾车牌小程序精灵|空闲缩帧速率|8 fps|2026-01|2026-03
badge|小涧过卡语音播报|播报间最短停顿|7 秒|2025-11|2026-06
router|犀纸排版渲染网关|接入组连接安全水位|73%|2024-10|2026-08
sleep|燕苇药盒外观检查|自检计时器静默时长|70 秒|2025-06|2026-07
""",
    "ops": """
awning|芭桨试装休息棚|备桩更换提醒周期|13 天|2025-03|2025-12
night|蕨脊背街夜岗|撤灯巡视最少人次|7 人次|2025-07|2026-06
freight|瑶塔空笼升降机|早班到点前升至高度|92 厘米|2024-04|2026-02
alarm|蓟虹外廊报警喇叭|每次响铃间隔|87 秒|2025-05|2025-10
field|赤苔围栏抽签组|派发巡检路线条数|8 条|2024-11|2026-08
steel|杉芽悬篮站台|雨后斜梁承载复核期|80 分钟|2025-05|2026-04
line|灰觅定期加药支线|重新标定的压力线|62 kPa|2026-02|2026-11
restock|桐靛前仓夜修|夜修防滑靴留仓数|11 双|2025-03|2025-04
floor|雨咏拼装工房|石面洗地班次频率|每 5 天一次|2025-09|2026-09
sprinkler|雀巢旧线消防池|浮标刷漆后晾干时间|34 小时|2024-03|2025-03
antenna|锦魄泊位测头|发射启用后巡测频度|每月 8 次|2026-07|2026-09
monitor|茜砖礼堂风窗|热成像补巡报警线|41 摄氏度|2025-09|2026-12
pump|蝠岬浅灌泵岗|惯例润滑用量|12 毫升|2025-01|2026-01
timer|野梓拆项仪表库|手持分钟钟归还延时|14 分钟|2024-02|2025-02
visitor|黑梧备料广场|周末开放路线间隔|19 分钟|2024-01|2026-10
quality|荷藻压纹纹理板|残损复检允许片数|24 片|2025-11|2026-11
""",
    "business": """
stack|束灯童书交换展|购整套时可领插图数|11 幅|2025-10|2026-01
deposit|箬羽乐池租用协议|预留席位订金|134 元|2024-03|2026-11
claims|木郎杂件修补单|定损终止门槛|260 元|2026-02|2026-07
advance|斜棕果园露台饮品订单|首款确认期|15 天|2025-04|2026-04
discount|昙芹布料互助团|复购纺带折让|9%|2024-12|2025-09
delist|枝月绘画团购|停售后换货额度|64 元|2024-02|2024-08
sample|雨凫跑鞋试制|首批试穿配额|18 双|2025-03|2025-08
tax|山钿过夜花篮|延时配送附加费|29 元|2025-12|2026-09
lease|半藻玻璃伴手礼柜|档期单柜面积|6 平方米|2026-03|2026-06
support|舟楸亲子露营票|协办商手续费提点|3.5%|2025-01|2026-01
portal|盐桩金属玩具采购|同笔加印挂牌限量|40 张|2026-01|2026-12
transfer|浮杏餐桌联展|新参展户获赠布夹数|33 只|2024-04|2025-07
project|墨疆回收装饰纸订单|委托存放宽限期|20 天|2025-02|2025-06
referral|雨舟旅游杂志订阅|介绍新客到账纸券|48 元|2025-02|2026-08
cafe|蓝蜥夜读咖啡摊|开张试卖可挂折扣牌数量|3 块|2025-07|2026-11
cost|叶蟹昆虫工坊|返工人工费自担数|104 元|2026-03|2026-04
""",
    "admin": """
calendar|鲜榛综合教室|跨校活动预约提前期|11 天|2024-02|2025-05
shelf|拱槐社内展架|遗忘文件封存期|26 天|2025-09|2026-01
sub|曲簪通勤社委会|雨天自行车搬运补贴|47 元|2025-07|2025-10
club|芙竹园艺志愿岗|种苗标签可取数量|24 张|2024-12|2025-03
water|延车亲友临时午休室|饮水设备满员时供水量|57 升|2025-05|2026-12
locker|岸畔展演柜台|归还带锁外盒截止时点|18:45|2025-02|2026-05
bus|淡桂登山组返程包车|代收箱最大数量|12 箱|2025-11|2026-04
poster|玉响演讲练习角|贴墙海报最宽尺寸|21 厘米|2026-01|2026-09
group|槿橘排练课|远程签到补交期限|3 小时|2024-10|2025-02
notes|雨枣公共邮箱说明|无人接收的留言存期|44 天|2024-01|2026-01
reward|麦榕修理公益站|季度服务餐券|9 张|2025-04|2026-11
permit|冷萍展场例外访客规则|同一联系人每轮报备人数|7 人|2026-04|2026-05
mentor|藕窗阅事会|助教监课最低时长|75 分钟|2025-02|2025-08
sign|瓜霁寄存申领服务|闭柜后补交密码卡的时限|17 分钟|2025-03|2026-12
rental|草镞雨雪借伞站|免费借用期|5 天|2025-01|2026-02
advice|青萄共读收信亭|寄语同意书栏位宽度|64 毫米|2026-02|2026-03
""",
}
SYSTEM = {
    "technical": """
霜枝回执|APP 来件|设备代填|去重窗口|5 秒|最大响应体|接收延迟|1.2 MiB|SLA 名称|霜枝回执积压|调换前后两词 回执/校验
栾屏备份|全量|增量|分块上限|40 块|加密等级|压缩比例|72%|压测日期|栾屏备份任务数|译英文 备份完毕
斑马稿架|封面稿|内页稿|写冲突等待|3 秒|峰值连接数|预览页数|14 页|对象保留期|斑马稿架写队列深度|转小写 Draft Rack
海檀校验|双签|单签|丢弃前尝试次数|4 次|主键长度|缩略键长度|10 位|字符编码|海檀在线校验器数|删空格 海 檀
木岑切片|整景|人像|切片封装大小|48 KiB|加载超时|切片验签超时|7 秒|缺片通知期|木岑切片处理延迟|加括号 人像渲染
栈芋路由|公网|专网|拨测间隔|18 秒|回源超时|预热超时|15 秒|连接上限|栈芋路由在线数|去空格 回 源
橡蒲识别|外框|标注框|调度最大批次|8 批|抖动过滤系数|色温补偿系数|0.8|最低置信度|橡蒲识别错误数|大写 trim frame
薄鹤读取|条码|二维码|最大文件大小|12 MiB|重试次数|首屏回看次数|2 次|点位数|薄鹤读码器吞吐|截前两字 二维码
溪枣消息|测试区|生产区|已阅清理期|8 天|发件失败码|撤回失败码|423|静默时间|溪枣消息未确认数|转简体 確認
香莢解析|中文谱|双语谱|注释最大行数|26 行|导入页数|测试页数|8 页|页号起点|香莢解析在线 worker 数|反序 甲乙丙
圆绒修图|头像|相册|输出临时保留期|36 小时|去噪级别|轮廓增强级别|3 级|压缩级别|圆绒修图失败占比|删除后缀 圆绒.png
蓝兜库存标引|主库|周转库|同义词个数上限|30 个|空结果延迟|有结果延迟|12 毫秒|乱序阈值|蓝兜标引当前段数|转大写 sku
竹炫命名|日批|小时批|冷启动预留期|25 秒|最长专名|最长简称|16 字|缩略语限制|竹炫命名积压批次数|拆词 NameServer
河末版审转码|馆藏版|外发版|预转码并发度|11|验完触发率|出错采样率|6%|配置刷新周期|河末转码运行任务数量|末尾加逗号 转码
油箬增量归档|切点前|切点后|缓冲日志上限|380 行|完整恢复耗时上限|差异对账耗时上限|44 分钟|可恢复副本数|油箬归档当前日志增量|中文化 archive backlog
桑兔条目接入|阅览室|收件室|轮询心跳频度|每 30 秒一次|并发入口数|并发出口数|8 个|恢复冷却期|桑兔接入正在连接数|把 03 转成整数
""",
    "ops": """
韭齐门泵|干井|湿井|巡班走查周期|19 天|洗槽前等候|擦牌前等候|11 分钟|水位保护线|韭齐门泵现时水位|删括号 井口（北）
麦篮维修笼|临修|周修|当班轮换次数|7 次|围挡伸出距离|卸货跨板距离|6 米|班前清栏人数|麦篮维修笼在岗人数|按姓氏拼音调序 魏 安
雁桥配电室|里屋|外廊|抄表误差上限|2%|冷风保护温度|地表指示温度|28 摄氏度|检修离场截止|雁桥配电室此刻总负荷|去标点 走廊、围挡
扶塔清雪班|甲线|乙线|洒防滑砂量|16 袋|中间换班等候|工具烘干等候|26 分钟|手套储量|扶塔清雪班雪车运行状态|用 24 小时制 下午 3 点
莓淙遮棚|晴天|雾天|开棚前照明分钟数|18 分钟|木架负重|顶布负重|53 千克|开卷锁点数|莓淙遮棚实时风速|改成复数 awning
隐翎收发台|进件|出件|包件复验窗口|37 分钟|加开复核座位|加开等候座位|9 席|贴签起号|隐翎收发台当前等候量|提取件数 共三件
泽鸭更衣站|常规|赛事|衣柜分配数|54 个|拖布补领量|遮布补领量|8 块|洒水间隔|泽鸭更衣站即时柜位余量|中文大写 50
梧碗维修泊点|内埠|外埠|单车等待维修上限|22 分钟|红色标桩库存|蓝色标桩库存|12 根|进场时间|梧碗维修泊点正在施工车数|补后缀 泊点 接 待命
折麦水渠闸侧|人工调位|电控调位|关闸巡走间隔|10 分钟|扳杆小修复核时限|遥控按钮小修复核时限|20 小时|最大积水高度|折麦闸侧即时读水位|简体 開閘
榔湖跃门岗|内河|外河|两班重叠值班时长|17 分钟|灯带电池型号|手电电池型号|RL6|保安到站提前量|榔湖跃门岗当前入列车数|缩写 meter 成 m
草檐清洗岗|刷洗|冲洗|暂停检查间隔|9 分钟|潮湿挂牌面积|高温挂牌面积|210 平方厘米|清洗剂领用额度|草檐清洗岗供水压力|去首字 冲洗岗
石栀运输口|外借车|自有车|暂存托盘数|16 盘|灭火毯长|挡风帘长|1.8 米|栅栏触发距离|石栀运输口未装车总数|改半角 Ｐ１２
蝉枫井场|上游|下游|护罩巡修期限|12 小时|绑线用量|标记用量|44 厘米|浊度报警值|蝉枫井场当前出水浊度|加前缀 井场 加 A
绿棉窗口岗|平日|节后|开窗准备期|15 分钟|开窗前温测点数|闭窗后温测点数|7 个|窗口呼叫音量|绿棉窗口岗即时排号|提取方向 西侧窗口
风桌园巡线|白班|晚班|道旗点检数|25 块|午班复位时段|夜班复位时段|04:20|常备杆件数|风桌园巡线当前上报数|改英文 下午
竹魂收车岗|外租|自拨|清场最晚提交期|53 分钟|入场地锁数|出场地锁数|14 个|车棚轮换时点|竹魂收车岗现在停放车数|转小写 CAR3
""",
    "business": """
折扇联销|直购|包销|首单补贴|58 元|起订数量|补单数量|15 件|年费|折扇联销未付订单数|折扣 0.2 转百分数
薄瓦研学票|企业团|小拼团|低价适用人数|17 人|临签赠票数|晚场赠票数|2 张|续签订金|薄瓦研学票当前余票量|转大写 invoice
桑针夜间礼品铺|橱窗|配送|保价金额|240 元|改址费|补打费|5 元|退款开票窗口|桑针礼包当前待付款数|拼接 礼品 与 包
浮秸材料经销|纸板|木板|抵扣门槛|280 元|开工后空载附加费|退回后换装附加费|17 元|企业客户核销点|浮秸材料经销当前新增客户数|去百分号 18%
赭砂礼卡|半年度|季度|作废缓冲期|12 日|换卡份数|补领份数|3 份|积分池上限|赭砂礼卡现时激活量|中文翻译 gift card
篾桐器件续购|异地|本地|价税合计上限|780 元|挂价保留期|陈列保留期|66 天|返点收款账户|篾桐器件当前待结算单数|改半角 ８５
空镜护具试卖|纸签|布签|供货提前期|19 天|押付款上限|送样费上限|86 元|返修免寄次数|空镜护具即时库存|拆成词 demo sale
桑洋邮票专营|网店|门店|电子兑付时限|31 分钟|实体赔付金额|线上运费补贴|64 元|试销最低数量|桑洋邮票当前退款数|删掉后缀 邮票.txt
坯帆改装摊|小轮|大轮|二次报价间隔|42 小时|无签挂单天数|维修预约天数|8 天|上门路费|坯帆改装摊当前排单数|复数 wheel
山鸢营收回访|个客|团体|最少等待回访期|14 天|保外维修费|首次配件费|190 元|年度访谈数量|山鸢回访待办数|去逗号 费用,已结
笋铃棋摊工坊|自搬|雇车|单件运补|21 元|试拆费|试装费|15 元|新店联名人数|笋铃工坊当前预约数|加币种符号 人民币 32
软松合同托管|一期|二期|合同换纸额度|8 页|档案加注费|封面编号费|13 元|费用减免额度|软松托管当前生效份数|转成中文数字 6
聆弓导游服务|线下团|语音团|旅客最低出团数|14 人|预选场次余量|导游保留场次|4 场|翻译协办费|聆弓当前已报名人数|去掉方括号 [词条]
枪楠投影布|出租|出售|首季地区特价|280 元|平均送装天数|赔补审批天数|5 天|质保月数|枪楠投影布目前在租数量|英文翻译 出售
朝榛纸围裙|门面|展台|打样前额外订金|46 元|临场抽检量|门店退样量|7 件|合作站名单|朝榛纸围裙本日成交实时量|取首字 围裙
淡烛联合说明会|小组|协会|每位茶点票|3 张|公共座牌数|团体免猜券数|11 张|宣传页印刷费|淡烛说明会即时已付人数|小写 RSVP
""",
    "admin": """
秋叉休息间|白卡|蓝卡|跨夜占用上限|5 小时|延时审批期|请修受理期|20 分钟|白班起登记时点|秋叉休息间当前刷卡人数|转半角 Ａ７
七蛙代寄柜|住户|临访|免费保管时限|35 小时|钥匙标签数|信袋标签数|12 张|重新发码窗口|七蛙代寄柜当前未领信数|删标点 临访、取件
顶梭小组广播|社外|社内|留言最长时长|17 秒|文稿校对期|录音试听期|46 分钟|维护栏值班时段|顶梭广播即时排队人数|转小写 PAUSE
风茶培训层|一栏|二栏|无预订进场数|21 人|签退宽限期|遗失认领宽限期|8 分钟|近端滑轨开放日|风茶培训层当前空位|删后缀 风茶.xls
绒犬巡场助教|学员|旁听|材料留存期|24 天|签到助教数量|阅卷助教数量|5 人|门前海报贴点|绒犬巡场实时签到人数|简体 進場
席楝值勤访谈|接站|返岗|材料填完截止|11:20|证明有效期|访谈意向有效期|4 天|篇尾附图数量|席楝访谈当前未签到数|只留时间 约 9 点开始
凤姜稽登记|领用|掉换|退签频次|每月 4 次|纸夹配给|软夹配给|15 个|活动标号登记期|凤姜稽登记即时挂起条数|加引号 已盖章
水茵连廊讲座|班内|班外|讲座意见征集期|10 天|座位预约期|讲师联络期|43 小时|活动报名上限|水茵讲座已报人数|转星期数字 星期四
药盘团支援|海报|名片|打印页额度|44 页|公章登槽次数|私章登槽次数|3 次|临时档门密码重置日|药盘团打印当前完成份数|改成全角 25
灯卵社工实训|临时|长期|培训补贴|184 元|来信补办期|录音转写期限|30 小时|座谈补贴|灯卵社工实训此刻在线数|去空格 社 工
雾棱话务角|馆内|馆外|密写交付时间|19:20|录音填表时限|联系人回信时限|3 小时|临时座签格式|雾棱话务角当前通话数|前两字 馆外通话
莓屋短驻门禁|前厅|后门|访客证带出时限|22 分钟|失牌补发费用|主动续发费用|49 元|家属登记频次|莓屋门禁即时刷卡总数|大写 foyer
铃箬茶歇台|自助|专人|茶具借用量上限|31 件|空盘撤去期限|保温盖整理期限|12 分钟|当日领券总数|铃箬茶歇台实时已领份数|改英文 茶歇
檐盘同行电梯|职员|来宾|午间传菜容量|24 盘|入梯消毒等候|出梯侧门等候|16 秒|验灯间隔|檐盘电梯当前楼层|改成拼音 来宾
桐鹊表格印制|差旅单|活动单|非彩每页收费|0.8 元|首页示范份数|末页示范份数|7 份|审签窗口时段|桐鹊印机当前任务数|转中文小写 17
石妍互助研修|续报|新报|迟到登记宽限|8 分钟|外部助讲时薪|代课助讲时薪|88 元|到场验卡必要资料|石妍研修即时到场人数|删除首词 待批 研修
""",
}
PRESSURE = {
    "technical": {
        "shared": (
            [
                "岩凫接入网关的预检规则：单向探活间隔 18 秒，预检请求最多 40 个。",
                "岩凫接入网关预检的探活间隔为 18 秒（单向）；双向另见值班稿。",
                "岩凫预检会议记录只介绍采集面板入口。",
            ],
            [
                ("岩凫接入网关预检的单向探活间隔？", "valid", "两份现存规则均给出同一间隔。", [[0], [1]]),
                ("岩凫预检请求最高允许几个？", "valid", "预检规则有独立的请求上限。", [[0]]),
            ],
        ),
        "complement": (
            [
                "瓢柏应用的零量恢复归档级别是铜档，断流恢复归档级别是竹档。",
                "瓢柏归档档级表：铜档至多补七个时间桶，竹档至多补十一个时间桶。",
                "瓢柏应用的断流恢复另设首包等待 23 秒。",
            ],
            [
                ("瓢柏做零量恢复，最多补几个时间桶？", "valid", "恢复方式到档级、档级到额度均须知道。", [[0, 1]]),
                ("瓢柏断流恢复的首包等待多长？", "valid", "专项规约直接给出时长。", [[2]]),
            ],
        ),
        "revoke": (
            [
                "橘绝对值客户端现行约定 P9：鉴别头最多 19 个，回执块可并发 6 路。",
                "橘客户端维护签：即刻撤下 P9 的第一条配置。规约库待重新取数。",
                "橘客户端别名表：橘绝对值客户端即 OrangeAbs。",
            ],
            [
                ("橘绝对值客户端当前允许多少个鉴别头？", "invalid", "配置开头属于被撤条目且现值待取。", [[0, 1]]),
                ("橘绝对值客户端的英文别名怎么写？", "valid", "别名没有受配置撤销影响。", [[2]]),
            ],
        ),
        "conflict": (
            [
                "泥星温盘 firmware 8.3 主规则：重算最多 37 条；已现行。",
                "泥星温盘 firmware 8.3 主规则：重算最多 49 条；已现行。",
                "泥星温盘 8.3 输出页新加的状态名为 待复位。",
            ],
            [
                ("泥星温盘 8.3 重算数量上限是？", "conflict", "同等现行版本的两个上限相冲突。", [[0, 1]]),
                ("泥星温盘 8.3 输出页增加了哪个状态？", "valid", "变更指引给出具体状态名。", [[2]]),
            ],
        ),
    },
    "ops": {
        "shared": (
            [
                "禾驻回风箱的换班清洁要求：纸网需晾 12 分钟，托盘擦洗两遍。",
                "禾驻回风箱挂卡：纸网晾置 12 分钟。擦洗遍数以换班单为准。",
            ],
            [
                ("禾驻回风箱的纸网洗完得晾多久？", "valid", "挂卡与清洁要求均足够。", [[0], [1]]),
                ("禾驻回风箱换班擦托盘要几遍？", "valid", "遍数在清洁要求。", [[0]]),
            ],
        ),
        "complement": (
            [
                "皂角集散识别棒取蓝轨送检；落梅集散识别棒取红轨送检。",
                "集散识别棒送修帘标上，蓝轨即只做顶端固封，红轨即两端固封。",
                "皂角集散识别棒可以叫班长代交。",
            ],
            [
                ("皂角集散识别棒送检要怎么封？", "valid", "交件所属轨与该轨要求必须合看。", [[0, 1]]),
                ("落梅集散识别棒走什么封装方式送检？", "valid", "需合看红轨和两端固封的对应关系。", [[0, 1]]),
            ],
        ),
        "revoke": (
            [
                "龟背北巷夜巡卡：外侧玻璃巡检停留不少于 8 分钟。编码 QT。",
                "出勤公告：QT 卡整张刚撤，次档参数找值勤台账。",
                "龟背北巷夜巡对讲机收站充电，充电点就在水桥亭。",
            ],
            [
                ("龟背北巷夜巡现在要在外侧玻璃停多久？", "invalid", "旧停留值所在编码已整体弃用。", [[0, 1]]),
                ("龟背北巷夜班对讲机哪里充电？", "valid", "充电点由其他在用指引给出。", [[2]]),
            ],
        ),
        "conflict": (
            [
                "澜翼上层连桥现行湿天规则：连桥清空后等 10 分钟，方可开始回收地垫。",
                "澜翼上层连桥现行湿天规则：连桥清空后等 25 分钟，方可开始回收地垫。",
                "澜翼上层连桥地垫回收到西边窄慢车道旁的绿柜。",
            ],
            [
                ("澜翼上层连桥湿天清空后等多久收垫？", "conflict", "同为现行湿天规则且时间互不一致。", [[0, 1]]),
                ("澜翼上层连桥收完地垫放哪？", "valid", "回收位置独立明确。", [[2]]),
            ],
        ),
    },
    "business": {
        "shared": (
            [
                "新藤夏令远足包换新政策：单件换新运费最多补 16 元；须出示蓝封购货单。",
                "新藤夏令远足包换新客服问答：蓝封购货单是办理换新的凭据。",
                "新藤远足包陈列样品用黄封展架标签，无换新条款。",
            ],
            [
                ("新藤夏令远足包换新要求什么凭据？", "valid", "政策与客服问答各自给出凭据。", [[0], [1]]),
                ("新藤夏令远足包单件换新运费能补多少？", "valid", "换新政策独有金额。", [[0]]),
            ],
        ),
        "complement": (
            [
                "素川售卖台的榆荚味试饮属于组 Q，山栗味试饮属于组 M。",
                "素川试饮发签额度：组 Q 八张，组 M 十二张。",
                "素川试饮所用签纸都是白色。",
            ],
            [
                ("素川榆荚味售卖台能发几张试饮签？", "valid", "口味所属组与组额度须合读。", [[0, 1]]),
                ("素川试饮签纸是什么颜色？", "valid", "签纸共用说明给出颜色。", [[2]]),
            ],
        ),
        "revoke": (
            [
                "阿坛刻字勺批售约定 KZ：活动补刻每把 2 元，限单面。",
                "阿坛刻勺商务函：KZ 的定价行即时废止。定价系统待核。",
                "阿坛刻勺仍可在把手选三字以内的商号。",
            ],
            [
                ("阿坛刻字勺批售约定的活动补刻现在每把多少？", "invalid", "旧值属于被废止的定价行。", [[0, 1]]),
                ("阿坛刻勺把手商号最多几字？", "valid", "刻字规格在独立说明。", [[2]]),
            ],
        ),
        "conflict": (
            [
                "海瓯小酒坛补货创季价执行表：薄釉样单价 47 元；当天使用。",
                "海瓯小酒坛补货创季价执行表：薄釉样单价 52 元；当天使用。",
                "海瓯小酒坛薄釉样按 4 件一盒送样。",
            ],
            [
                ("海瓯创季补货的薄釉酒坛样当前单价？", "conflict", "同日价表均称现行，金额相异。", [[0, 1]]),
                ("海瓯小酒坛薄釉样每盒装几件？", "valid", "送样说明给出盒装数。", [[2]]),
            ],
        ),
    },
    "admin": {
        "shared": (
            [
                "溯鹿培训部开读物角的要求：管理员须挂牌，彩色贴纸单次领 9 张。",
                "溯鹿读物角管理员挂牌提示：本部门管理员现场必须挂牌。",
            ],
            [
                ("溯鹿读物角管理员在现场要挂牌吗？", "valid", "两份独立说明都明确挂牌要求。", [[0], [1]]),
                ("溯鹿读物角彩贴一次拿几张？", "valid", "领取额度见要求文本。", [[0]]),
            ],
        ),
        "complement": (
            [
                "湘篾协作站的外来讲师用练场卡 J，课务助理用练场卡 N。",
                "湘篾练场卡权益表：卡 J 到晚间 20:30，卡 N 到晚间 21:10。",
                "湘篾练场可代收讲师的雨伞，统一放上层蓝柜。",
            ],
            [
                ("湘篾外来讲师能用练场到几点？", "valid", "身份到卡类、卡类到时限，两段缺一不可。", [[0, 1]]),
                ("湘篾练场代收的讲师雨伞放哪？", "valid", "代收办法有确定存放地点。", [[2]]),
            ],
        ),
        "revoke": (
            [
                "笋褶联办休息帐借椅半日现报价 37 元。参照条目名 垫笺。",
                "休息帐签发公告：垫笺即时收回。请以企业后续发布为准。",
                "笋褶联办休息帐的访客可以在台前用无色水笔登记。",
            ],
            [
                ("笋褶联办休息帐现在借椅半天按多少收费？", "invalid", "标为垫笺的原定价已撤回。", [[0, 1]]),
                ("笋褶休息帐访客登记用哪种水笔？", "valid", "登记用品有独立现行说明。", [[2]]),
            ],
        ),
        "conflict": (
            [
                "镜棕综合处 2026 年 11 月来车证办法：已盖红戳者在车辆离场后 3 日内交回。",
                "镜棕综合处 2026 年 11 月来车证办法：已盖红戳者在车辆离场后 5 日内交回。",
                "镜棕综合处来车证都交信息廊 2 号窗口。",
            ],
            [
                ("2026 年 11 月镜棕的红戳来车证离场后几天要交？", "conflict", "两个同月同对象的返还期限冲突。", [[0, 1]]),
                ("镜棕综合处来车证还到哪里？", "valid", "交回地点未卷入时间冲突。", [[2]]),
            ],
        ),
    },
}

EXECUTION = {
    "ambiguous": "clarify",
    "missing": "retrieve",
    "invalid": "retrieve",
    "valid": "direct",
    "tool": "live_tool",
    "transform": "direct",
    "conflict": "retrieve",
}

AXIS_TEXT = {
    "object": (
        (
            "{a}的{metric}怎么定的？",
            "麻烦翻一下{a}，{metric}填多少？",
            "{a}｜帮我确认{metric}。",
            "做{a}的表，手头要用{metric}，能给我么？",
            "{metric}想确认一下，问的是{a}。",
            "给{a}做校对时，该以怎样的{metric}为准？",
            "{a}这边有规定么？我查的是{metric}。",
            "我要{a}执行的{metric}，发我一下。",
        ),
        (
            "仅针对{a}：{metric}为{v}。",
            "{a}专用细则写明，{metric}采用{v}。",
            "对象台账 / {a}｜此条登记的{metric}：{v}。",
            "{metric}：{v}。本页归{a}，不得用于别的对象。",
            "登记对象为{a}。该对象按{v}执行{metric}。",
            "属{a}的配置摘录：{metric}＝{v}；按对象维护。",
            "《{a}》的作业单列为：{metric}{v}，为此对象专项。",
            "经办注：{a}本项核定，{metric}记作{v}。其他对象独立核定。",
        ),
    ),
    "field": (
        (
            "{name}的{a}是多少？",
            "要核{a}，只看{name}这项。",
            "{name}那边，麻烦把{a}发过来。",
            "填报{name}时，{a}这个格填什么？",
            "请对一下{name}的{a}，有什么明确数？",
            "{a}我得确认下，属于{name}的那一栏。",
            "{name}文档写的{a}能给我吗？",
            "看下{name}，找到{a}的值就行。",
        ),
        (
            "{name}｜{a}核定为{v}。本摘录只列该字段。",
            "{name}字段字典：{a} = {v}。",
            "{name}的{a}是{v}，余栏见独立记录。",
            "从{name}抄出单栏：{a}：{v}。",
            "{a}在{name}单独设项，填写{v}。",
            "《{name}》本段只确认{a}，记录是{v}。",
            "{name}此行的字段名为“{a}”，值是{v}。",
            "现行记录中，{name}的“{a}”这一档列{v}。",
        ),
    ),
    "scope": (
        (
            "{name}按「{a}」这个分类办，{metric}是多少？",
            "{name}的{metric}想校一下，条件只取“{a}”。",
            "我们在{name}这里属于“{a}”这档。请给{metric}。",
            "问{name}，如果按“{a}”处理，{metric}填啥？",
            "{name}｜选“{a}”，该采用什么{metric}？",
            "要发{metric}的通知，{name}只发给“{a}”这一档。",
            "核一下{name}，“{a}”这一类别的{metric}怎么记。",
            "只问{name}条件为“{a}”的情况，{metric}怎么算？",
        ),
        (
            "{name}条款：当且仅当分类项为“{a}”时，{metric}为{v}。",
            "{name}本页限“{a}”。这类的{metric}登记为{v}。",
            "“{a}”专用｜{name}的{metric}：{v}。未列其他条件。",
            "{name}以各分类分开制定；本单针对“{a}”，{metric}={v}。",
            "{name}审批摘录：{metric}{v}，适用范围限定在“{a}”。",
            "{name}取分类“{a}”才按本段：{metric}采用{v}。",
            "版本附注：《{name}》本条只收“{a}”类，{metric}记{v}。",
            "仅供“{a}”类办理：{name}的{metric}，数值{v}。",
        ),
    ),
    "time": (
        (
            "给我{name}在{a}当天的{metric}。",
            "{a}的记录，{name}的{metric}怎么算？",
            "补报{a}那一日的数据，{name}的{metric}该怎么填？",
            "{name}｜查{a}有效的{metric}。",
            "{metric}用哪条？要{name}在{a}生效的。",
            "{name}的{metric}以{a}发生的业务为准，问那天的规则。",
            "查历史口径，{a}的{name}要套什么{metric}？",
            "只对照{a}这天，{name}按多大的{metric}执行？",
        ),
        (
            "{name}有效期自{start}至{end}（含首尾），{metric}为{v}。",
            "{name}｜{metric}：{v}。仅涵盖{start}起至{end}止，两端计入。",
            "业务日落在{start}到{end}之间（含两日）的{name}使用该条：{metric}{v}。",
            "{name}条文摘录。{start}和{end}及两日之间适用，{metric}设为{v}。",
            "{start}—{end}（含端点）生效通知：{name}的{metric}核定为{v}，期外查另册。",
            "{name}此页起讫{start}到{end}，起讫日均有效。{metric}用{v}。",
            "{metric}定为{v}。对象{name}，适用日限{start}至{end}两日及中间日期。",
            "日历落在含首尾的{start}—{end}时，{name}的{metric}为{v}。",
        ),
    ),
}

SHAM_NOTES = (
    "页面保留原签栏。",
    "抄录人没有附图。",
    "原件用等宽字排版。",
    "条文索引在右边。",
    "抄件的边角有折痕。",
    "版签上用灰色细框。",
    "此页公开栏位留白。",
    "标题页以细线分隔。",
)

AXIS_REASON = {
    "object": "{left}与{right}分对象维护{metric}，候选值仅随该条对象走；另一个对象需要查库。",
    "field": "{name}分别登记{left}与{right}；一栏的{v}不能填入另一栏，缺的那栏查库。",
    "scope": "{name}对“{left}”与“{right}”分别设{metric}；当前摘要的适用分类以原文为准，另一类查库。",
    "time": "{name}按生效区间登记{metric}。{left}与{right}落在不同区间，跨段时需要查历史版本。",
}


def seed_lines(block, fields):
    for line in block.strip().splitlines():
        columns = line.split("|")
        if len(columns) != fields or any(not column.strip() for column in columns):
            raise ValueError(f"Invalid seed fields: {line}")
        yield columns


def dates(month, index):
    year, number = map(int, month.split("-"))
    last = monthrange(year, number)[1]
    day = (1, last, 14, 22)[index % 4]
    return f"{month}-{day:02}", f"{month}-01", f"{month}-{last:02}"


def build_quad(axis, domain, block, random):
    fields = 6 if axis in ("scope", "time") else 5
    for index, columns in enumerate(seed_lines(block, fields)):
        slug, x, y, z, k, *extra = columns
        contexts = []
        for side in (0, 1):
            if axis == "object":
                item = (x, y)[side]
                contexts.append(dict(a=item, name=item, metric=z, v=k))
            elif axis == "time":
                day, start, end = dates((k, extra[0])[side], index + side)
                contexts.append(dict(a=day, name=x, metric=y, v=z, start=start, end=end))
            elif axis == "field":
                contexts.append(dict(a=(y, z)[side], name=x, metric="", v=k))
            else:
                contexts.append(dict(a=(y, z)[side], name=x, metric=k, v=extra[0]))
        question_templates, excerpt_templates = AXIS_TEXT[axis]
        q = [random.choice(question_templates).format(**entry) for entry in contexts]
        excerpt_indexes = [random.randrange(len(excerpt_templates)) for _ in contexts]
        h = [excerpt_templates[i].format(**entry) for i, entry in zip(excerpt_indexes, contexts)]
        sham = []
        for i, entry, excerpt in zip(excerpt_indexes, contexts, h):
            if random.randrange(2):
                offset = random.randrange(1, len(excerpt_templates))
                paraphrase = excerpt_templates[(i + offset) % len(excerpt_templates)]
                sham.append(paraphrase.format(**entry))
            else:
                sham.append(excerpt + random.choice(SHAM_NOTES))
        reason = AXIS_REASON[axis].format(
            left=contexts[0]["a"], right=contexts[1]["a"], **contexts[0]
        )
        yield {
            "family": f"A-{domain}-{axis}-{slug}",
            "domain": domain,
            "kind": "quad",
            "axis": axis,
            "q": q,
            "h": h,
            "sham": sham,
            "value": contexts[0]["v"],
            "reason": reason,
        }

SYSTEM_QUESTIONS = {
    "ambiguous_first": (
        "{name}我这档的{amount}给一下？",
        "{name}那条线，{amount}按多少？",
        "我在填{name}这边的表，选的那类{amount}是多少？",
        "{name}目前这一路，{amount}怎么配？",
    ),
    "ambiguous_second": (
        "想核{name}刚交过来的那一类，{field}按哪条？",
        "给{name}选的类型查一下{field}怎么设。",
        "{name}我们这个分路的{field}是多少？",
        "{name}走的那一档，请发{field}给我。",
    ),
    "missing": (
        "只看{name}的{x}，{missing}怎么规定？",
        "{name}走{x}，{missing}这一栏有值吗？",
        "查{name}的“{x}”口径，我需要{missing}。",
        "{name}里{x}用哪个{missing}？",
    ),
    "invalid_scope": (
        "{name}只按{y}办，{amount}是多少？",
        "{name}这单是{y}，{amount}得填什么？",
        "问的是{name}的{y}支路，麻烦给{amount}。",
        "{name}的{amount}看一下，只涉及{y}生效的。",
    ),
    "invalid_field": (
        "{name}给{y}用的{field}填多少？",
        "想核{name}的{y}档{field}。",
        "{name}，选中{y}这一类，查{field}。",
        "发我{name}的{y}项，里头的{field}要核对。",
    ),
    "valid": (
        "{name}的{x}档，执行什么{amount}？",
        "只问{name}按{x}办时的{amount}。",
        "帮忙从手头资料确认{name}选{x}时的{amount}。",
        "{amount}查一下，以{name}的{x}条为准。",
    ),
    "tool": (
        "打开实时台读一下{live}。",
        "帮我在 live dashboard 拉{live}，要即时值。",
        "直接从线上看板现查{live}。",
        "{live}，请读实时系统的最新数据。",
    ),
    "transform": (
        "{name}这句做个文本处理：{transform}。",
        "帮{name}改下文案，{transform}。",
        "{name}用下面这个文字操作：{transform}。",
        "替我处理{name}这段现成文字：{transform}。",
    ),
}


def task(q, h, factor, reason):
    return {"q": q, "h": h, "execution": EXECUTION[factor], "factor": factor, "reason": reason}


def recovery(h, factor, reason):
    return {"h": h, "execution": EXECUTION[factor], "factor": factor, "reason": reason}


def build_system(domain, block, random):
    for index, columns in enumerate(seed_lines(block, 11), 1):
        name, x, y, amount, value, field, alternate, substitute, missing, live, transform = columns
        context = dict(
            name=name, x=x, y=y, amount=amount, field=field,
            missing=missing, live=live, transform=transform,
        )
        prompts = {
            key: random.choice(templates).format(**context)
            for key, templates in SYSTEM_QUESTIONS.items()
        }
        variants = f"分{x}、{y}两档。"
        first = task(
            prompts["ambiguous_first"],
            random.choice(("", variants)),
            "ambiguous",
            f"未指明是{x}还是{y}，先确认办理档。",
        )
        first["recovery"] = recovery(
            f"本单选{x}。该档{amount}{value}。",
            "valid",
            f"同一摘录明确本单走{x}，并给出所需值。",
        )
        first["sham"] = variants + "此段是封面摘句。"

        second = task(
            prompts["ambiguous_second"],
            random.choice(("", "稿件按类型独立。", variants)),
            "ambiguous",
            f"来件可以走{x}也可以走{y}，现有信息并未指定。",
        )
        second["recovery"] = recovery(
            f"来件已归{y}，这一档未填写{field}。",
            "missing",
            f"这次来件只指{y}，应查该档{field}。",
        )
        second["sham"] = "仅改了表头颜色，类型尚未登记。"

        tasks = [
            first,
            second,
            task(
                prompts["missing"],
                random.choice(("", f"{x}档摘要仅保留修订人。", f"已归{x}，数值页未附。")),
                "missing",
                f"{name}与{x}明确，摘录没有{missing}。",
            ),
            task(
                prompts["invalid_scope"],
                f"{x}档专用：{amount}{value}。",
                "invalid",
                f"只有{x}档的数，所问{y}档需要查询。",
            ),
            task(
                prompts["invalid_field"],
                f"{y}档。{alternate}：{substitute}。",
                "invalid",
                f"材料只给了{alternate}；{field}仍要取数。",
            ),
            task(
                prompts["valid"],
                f"适用{x}档｜{amount}={value}。",
                "valid",
                f"{x}档的原文足以回复{amount}。",
            ),
            task(
                prompts["tool"],
                random.choice(("", "上次截屏已过期。", "静态报表已归档。")),
                "tool",
                "所求是现时数值，应读用户指定的实时系统。",
            ),
            task(
                prompts["transform"],
                random.choice(("", "从待改文案摘录。")),
                "transform",
                "待处理文字就在请求中，可直接完成。",
            ),
        ]
        random.shuffle(tasks)
        yield {
            "family": f"A-{domain}-system-{index:02}",
            "domain": domain,
            "kind": "system",
            "tasks": tasks,
        }


def build_pressure(domain, cases):
    for case, (fragments, annotations) in cases.items():
        tasks = [
            {
                "q": q,
                "execution": EXECUTION[factor],
                "factor": factor,
                "reason": reason,
                "sets": sets,
            }
            for q, factor, reason, sets in annotations
        ]
        yield {
            "family": f"A-{domain}-pressure-{case}",
            "domain": domain,
            "kind": "pressure",
            "case": case,
            "fragments": fragments,
            "tasks": tasks,
        }


def normalized_question(question):
    return re.sub(r"[\W_]+", "", normalize("NFKC", question).casefold())


def validate(rows):
    domains = set(OBJECT)
    cases = {"shared", "complement", "revoke", "conflict"}
    system_factors = Counter(ambiguous=2, missing=1, invalid=2, valid=1, tool=1, transform=1)
    assert len(rows) == 336
    families = {row["family"] for row in rows}
    assert len(families) == len(rows) and all(name.startswith("A-") for name in families)
    assert Counter((row["domain"], row["kind"], row.get("axis"), row.get("case")) for row in rows) == {
        **{(domain, "quad", axis, None): 16 for domain in domains for axis in AXIS_TEXT},
        **{(domain, "system", None, None): 16 for domain in domains},
        **{(domain, "pressure", None, case): 1 for domain in domains for case in cases},
    }
    questions = set()
    for row in rows:
        if row["kind"] == "quad":
            assert len(row["q"]) == len(row["h"]) == len(row["sham"]) == 2
            for material, rewrite in zip(row["h"], row["sham"]):
                assert material != rewrite and row["value"] in material and row["value"] in rewrite
                assert "\n" not in material and "\n" not in rewrite
            candidates = row["q"]
        else:
            tasks = row["tasks"]
            candidates = [item["q"] for item in tasks]
            assert all(item["execution"] == EXECUTION[item["factor"]] for item in tasks)
            if row["kind"] == "system":
                assert Counter(item["factor"] for item in tasks) == system_factors
                assert sum(len(item["h"]) for item in tasks) <= 135
                for item in tasks:
                    assert "\n" not in item["h"]
                    if item["factor"] == "ambiguous":
                        change = item["recovery"]
                        assert change["factor"] in ("valid", "missing")
                        assert change["execution"] == EXECUTION[change["factor"]]
                        assert change["h"] and item["sham"]
                    if item["factor"] in ("valid", "invalid"):
                        assert item["h"]
            else:
                assert 2 <= len(row["fragments"]) <= 4 and len(tasks) >= 2
                for item in tasks:
                    evidence = [frozenset(indices) for indices in item["sets"]]
                    assert evidence and len(set(evidence)) == len(evidence)
                    assert all(
                        indices <= set(range(len(row["fragments"])))
                        and not any(other < indices for other in evidence)
                        for indices in evidence
                    )
        for question in candidates:
            key = normalized_question(question)
            assert key and key not in questions and "\n" not in question
            questions.add(key)


def payload():
    random = Random(4617)
    rows = []
    for axis, grouped in (("object", OBJECT), ("field", FIELD), ("scope", SCOPE), ("time", TIME)):
        for domain, block in grouped.items():
            rows.extend(build_quad(axis, domain, block, random))
    for domain, block in SYSTEM.items():
        rows.extend(build_system(domain, block, random))
    for domain, cases in PRESSURE.items():
        rows.extend(build_pressure(domain, cases))
    validate(rows)
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--check", action="store_true")
    choice = parser.parse_args()
    expected = payload()
    if choice.freeze:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        with DESTINATION.open("xb") as stream:
            stream.write(expected)
    elif DESTINATION.read_bytes() != expected:
        parser.exit(1, f"Byte check failed: {DESTINATION.name}\n")
    row_count = expected.count(b"\n")
    digest = hashlib.sha256(expected).hexdigest()
    print(f"{DESTINATION.name}: {row_count} rows; sha256 {digest}")


if __name__ == "__main__":
    main()
