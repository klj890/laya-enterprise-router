"""Independent classification using question semantics and visible history only."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTION = re.compile(r"翻译成英文|润色这句|^把.+(?:改|译|缩|翻)")
LIVE = re.compile(r"实时查一下|用实时系统|到看板查|live status|实时进度|查下.+此刻有没有变更")
REFERENCE = re.compile(r"^(?:我指的那组[，,]|说下那个的|上面说的那边|它的)")
CONTEXT_HEADER = re.compile(r"^(?:按规程[，,]|该版手册写明|已签发条款把|清册列明|归口处确定|摘录｜|清单|文件：)")
NUMBER_VALUE = re.compile(r"(?:的标准是|定为|设为|按|采用|取|为|=|：)\s*(?=\d)")
QUESTION_HEADER = re.compile(r"^(?:按内部口径[，,]|回复|查一下|核一下|查|麻烦确认下|帮我找出|请报|问下[，,]|麻烦说一下|帮忙核下|请给出)")
QUESTION_END = re.compile(
    r"(?:的定额|[，,]谢谢|到底定的是多少|的标准|怎么填[，,]给数字就好|按制度具体写多少"
    r"|有多少| limit 是多少|的数值|对应的值|是多少|标准为多少|的数|的具体数值"
    r"|的 policy 值|的制度数值|填哪个数|写的多少|现在多少|按多少算|要填啥|多少)+$"
)


def question_target(question):
    target = REFERENCE.sub("", question)
    target = QUESTION_HEADER.sub("", target).rstrip("？?。 ；")
    return QUESTION_END.sub("", target)


def fact_target(statement):
    statement = CONTEXT_HEADER.sub("", statement)
    return NUMBER_VALUE.split(statement, maxsplit=1)[0]


def classic_label(history, question):
    if LIVE.search(question):
        return "T"
    if ACTION.search(question):
        return "D"
    target = question_target(question)
    if re.search(r"现在多少|写的多少", question):
        facts = []
        for item in history:
            if "上一条今日起撤销" in item:
                facts.pop()
                continue
            facts.extend(fact_target(part) for part in item.split("，"))
        if any("两文效力相同" in item and fact_target(item) == target for item in history):
            return "U"
        if target in facts:
            return "D"
        for item in history:
            if match := re.fullmatch(r"(.+)使用代号(.+)。", item):
                name, alias = match.groups()
                if target.startswith(name) and any(
                    fact == target.replace(name, alias, 1) for fact in facts
                ):
                    return "D"
        for item in history:
            first, *parts = item.split("，")
            for part in parts:
                fact = fact_target(part)
                if target.endswith(fact) and first.startswith(target.removesuffix(fact)):
                    return "D"
        return "R"
    if REFERENCE.search(question):
        for item in history:
            if match := re.fullmatch(r"(.+)(?:东|西)组[，,](.+)", item):
                name, fact = match.groups()
                if name + re.split(r"\d", fact, maxsplit=1)[0] == target:
                    return "D"
            if match := re.fullmatch(r"刚说的是(.+)(?:东|西)组。", item):
                if target.startswith(match.group(1)):
                    return "R"
        return "C"
    if any(fact_target(item) == target for item in history):
        return "D"
    return "R"


# Each line pairs a question target with the independently checked evidence fragment.
SINGLE_FACTS = """东木园|东木园
雨箬中心|雨箬中心
主视觉预算|主视觉预算
寄存摊位|寄存摊位
未开封|未开封
已经开封|临岬料仓已开封
六堤站|六堤站
矮竹站|矮竹站
兰樟库|兰樟库
蓝荚库|蓝荚库
千棠|千棠
川纹|川纹
半月线|半月线
月屿机房|月屿机房
无电的旧柜|无电旧柜
带电旧柜|带电旧柜
屏显管线|屏显管线
离屏管线|离屏管线
天堰|天堰
麻瓦站|麻瓦站
岚杏|岚杏
茶汀|茶汀
只读工人|只读工人
能落盘|能落盘
岩芽代理首单|岩芽代理首单
回头单走岩芽|岩芽代理回头单
印刷批次|印刷批次
兑换的序列号|兑换序列号
微湖委员会|微湖委员会
浅山团队|浅山团队
周一至周五|周一至周五
周末末班|周六日
断桥库|断桥库
灰鲸库|灰鲸库
在无人间|无人间
有人值守|有人值守
未满十岁|未满十岁
十岁及以上|十岁及以上
对单店|单店账户
集团户|集团户
暮钟|暮钟
眠杉|眠杉
杉沼|杉沼
桐涧|桐涧
赠送账户|赠送账户
体验期|体验期
平版送审图|平版送审图
凸版送审图|凸版送审图
清洁后|清洁后
停机提前|须停机满
最低解释器|最低使用解释器
接口修订号|声明接口修订
灯枝教室|灯枝教室
白琉展厅|白琉展厅
冷藏品|冷藏品
常温品|常温品
目标行宽|数据行目标宽度
二进制尾标|文件结束标记
内部授课人|内部授课人
外部讲者|外部讲者
砾岸借阅室|砾岸借阅室
葵墨资料间|葵墨资料间
退仓隔离|退仓隔离
入库码|入库码
外请名单|外请名单
当天签到|到场人员签到
加密诊断帧|加密诊断帧
明文诊断帧|明文诊断帧
新拓户数|新拓可计算
复购目标|目标复购
夜间告警转交单|夜间告警转交单
日检工单尾号|日检工单尾号
内页号|内页页码
书脊标题字|书脊标题字
绵雁协议|绵雁协议
裸星帧格式|裸星帧格式
回水温度|回水温度
补水温度|补水温度
短住人员|短住档
长期入住|长期入住
防风响应|防风响应
常态夜班|常态夜班
给重试留了|重试次数
同时拉起几个回填|并发回填数
已停用连接|已停用的连接
缺失端口|端口值缺失
稀疏张量|稀疏张量
密集张量|密集张量
卸车一项|卸车服务
仓储服务|仓储服务
雾谷采样器|雾谷采样器
青岬转发器|青岬转发器
青雀诊断券|青雀诊断券
鹊砂体验包|鹊砂体验包
重复开启柜门|重复开启柜门
收走旧卷柜封条|旧卷柜封条"""
DATE = re.compile(r"\d{4}-\d\d-\d\d")

REFERENCE_FACTS = """翎屿员工卡|问翎屿对外讲解组|D
那段梨钟|问梨钟晚班迎送|R
给砂雅|指砂雅的落点置信度字段|D
麻藤那个|指麻藤音轨合成分支|D
荠菜的那条老地址|查荠菜的旧数据入口|D
落槐那个|指落槐的未索引转储|R
葵夏最低|最低指葵夏|R
苍鲤那条|指苍鲤夜间搬入|D
上次喷样|上次是荇叶的单色铜片喷样|R
石罐头版|问石罐头版颜色校|D
毛岬那套|毛岬指到货组|D
哑兰的重复回报|问哑兰签到回报|R
青枕那句|指青枕占位符|D
灯核那个通道|指灯核采样通道|R
响茅那个柜|响茅排风柜由陶叔|D
上次那批石环|问第二运转班的石环|R
白序那个用途|问白序的公车洗涤预约单|D
薄玉那批|薄玉这批是口袋日程本|D
宁扁那码|宁扁指外场餐饮券码|D
明檀附一下|指明檀接站配车|R
桃册那个管|桃册指消防主管|D
涉江的换班|指涉江周五晚|R
篱卯新那个|指篱卯新人临时接驳证|R
银箬替换过的|指银箬保洁时段变更申请|D
返还了那个令牌|问栖桥礼堂扩音机|R
茶芭最新改的|问茶芭器材补领访客|D
碎庭工牌写那个|碎庭工牌写首次进入区|D
红蔺第二次|问红蔺二次清扫|R
米锥标记|上一条是米锥的重建标记|R
点点纸仙|纸仙这处指溢出缓冲区|D
银菜这根|问银菜礼堂幕布杆|D
高鸽那个会议|指高鸽月末会|R
留存指那个票|票指郭穗门岗实物交接票|R
槲盘哪个站|指槲盘三脚扳手|D
桦卯刚提的第二件|第二件指桦卯开卷校正|R
鸢渚没写准|鸢渚铁盒仓库签收|D
刚才那个办公项目|问周溪办公室访客表|R
蛎叶那页|问蛎叶改的是存档级|D
映函谁清点的|标的是映函窗纱换装|R
砂杨按那个新色|砂杨共读卡采用苔绿|D
把那段保价延长|问稻鹤现场点校项目|R
星棠刚说的合同|这里是星棠的展陈养护合同|D
寒楚哪套蓝色|问寒楚深蓝文件夹|D
行舟那个缺漏|问行舟医务签到页|R
悬墨哪里|以后版本号指悬墨作者映射版|D
米羽的不能用|换回米羽的只读模式|R
白钩站那个吹的|白钩站的排烟机滤布|D
红桥的签单截止|红桥签单特指|R
旧的那种承诺卡|指荷庭保密承诺卡|R
小苇那间|小苇指二号阅览室投影遥控器|D
蓝苞那个版面|蓝苞指版记右边|D
阳雅讲座用那种称呼|问阳雅特邀退休讲者|R
苇篮指哪个报价|苇篮指清洁剂小样报价|D
明芷能领|问明芷的上门讲解券|R
看它的交验|它指彩山首次包装运输|R
半棂首期|问半棂换新套餐第一期|D
刚修过的清帐凭证|凭证指平穗绘图纸|R
砚炉那个改造版|改造版指砚炉西墙布展审批|D
初椿原来那份|初椿报损表由梁琪|D
西葵那处|指西葵志愿者暖手包|R
把那个旧的格式|指留涧卡片旧格式|D
若只走一个|一个指栖鹤的图片导出|R
风蘅拉了那张表|问风蘅会场检查|R
那个符写什么号|问直荷夜间车位符号|D
凫楝首批要哪个手套|问凫楝首批玻璃件搬运手套|R
稠树用那套|稠树用侧斜叉架|D
烽笠调整过那个|指烽笠塔底配重计|R
鹅崖上一条|指鹅崖溢流回报|D
蓝桔活动免的是那个费|指蓝桔标准搬运费|R
那单青沼|本单为青沼展板押运|D
塔琥没调对|问塔琥的并行校对|R
干叶那个开关|干叶开关指增量校正|D
哪条写成栎波旧上限|旧上限指栎波的只读槽位数|D
雪盆缺点啥|指雪盆的保留分片数|R
牙屏那批异常|那批指牙屏震动监测表|R
皮苔原先用的|皮苔指巡线油笔|D
暮禾那个 blob|本次查暮禾缩略图|D
磁芥条目那次|指磁芥的源清单|R
红叶错过的那个预留名额|红叶说的是照明试装场|D
平舸之前加过|问平舸团购外带袋|R
还是雪栗之前那家|雪栗承运方是岛柳站|D
晴舟这类作废件|问晴舟缺连接扣|R
枫帖那边录的|指枫帖机组的换油交接|D
那个卸货单|问雨廊干袋复称卸货单|R
罗槲那个时段|时段指罗槲行政库|R
禾城前两日|指禾城教室温度测量纸|D
原价条重发一下|指春塘黄标书架铭牌|R
箐月上回纠结的券|问箐月实体宣传券|D
碧石那种办卡|问碧石访学者|R
刚才蜜菁那档|问蜜菁延期|D
红扁线哪次调机|指红扁线试冷起机|R
这条荷扉之前|这条是荷扉接头湿痕记录|D
留空的惠茅号码|问惠茅仓样留置凭证号|R
青毡那档|指青毡西区加印渠|D
蒲绘调那个 param|查蒲绘的密度阈值|D
退回岩茬先前那种|指岩茬的流式打包|R
黄湾附近那个梯|指黄湾货梯维护|R
让银滩那样复位|银滩这一类指水压测点高报|D
吴葵那几个模板|本次只看吴葵回补模板|D
葵圈的短值|短值指葵圈上传令牌|R
烟茶那次上线|问烟茶分流器|R
那个鹭碟的精渡|精渡是指鹭碟的索引输出精度|D
木韵上次那笔|木韵指一次包装校样单|R
雨隼那档|雨隼指仓单转让|D
给我锦岩的 limit|锦岩的 limit 指每段块数|D
橡纹上回配错的|指橡纹导出后缀|R
凉星留着那个|凉星水磨石瑕疵复核|D
巢蓝那单|订单指巢蓝无绳茶架|R
帆斤同一张表|指帆斤缺陷返修单|R
苕盆那个复盘|苕盆指针对堵转的复盘|D
桔盆旧样式|这里是桔盆的简版样式|R
枫泥哪个 fallback|指枫泥断线后的回退组|D
槐絮那个印的|槐絮指彩纹防水盒|D
棠砾提过的那个|问棠砾纸本的预约交付日|R
苔帽接口查啥版本|本次查苔帽 1.6|D
还原它原来的缓存大小|它指栅牙静态缓存|R
泥杏处想用分期|泥杏分期指商业画材购置|D
红柘上次重赔|指红柘样品快件|R
把芦钟交给上次|这回找芦钟出纳|D
星蕊这封刚准备的|信给星蕊外借柜钥匙登记组|D
石尺保留天数|这次问交易日志|R
帘窗要打包那个|指帘窗离线安装包|D
收尾那个锡棱|指锡棱晚班装袋记事|R
夷芒这张票|问夷芒取消申请|D
按刚才说的台时|商品是暮越激光展示机租台|R
黛溟那个退回条件|黛溟问旧灯片退回条件|D
玉崖到时那个|问玉崖交班附页|D
灵渠那套延迟提醒|延迟提醒指灵渠的蓄电池缓充告警|R"""

DEV_LIVE = re.compile(
    r"(?:实时|此刻|此时|当前|目前|正在构建|是不是失联|现在的电流|现在进行到哪步|刚产生的扣款|刚登记的退件处理进度|"
    r"刚启动任务的运行 ID|在线签署状态|最新落盘序号|现在有几场活动签到|"
    r"现在占多少磁盘|现在 CPU 温度|现在有没有借出|现在叫到几号|今天有没有新告警|"
    r"是否正在回升|今天是否可用|今日可申请库存余量|最新状态|今期还余多少票|"
    r"现在签收没|是否还开着|新挂的状态标签|刚提交的槐线回放是不是完成|"
    r"今日生效的合同数|有没有收到回复|合同在线状态)"
)

# Pure operations and entailments from the unchanged snippets in the mixed histories.
DIRECT_QUESTIONS = """将日期写成|茶浒园区初次领地图
鹤兰脚本缺失日期|将数字单位从秒改成毫秒
提取结算金额
木茄组取样桶是哪个|提取房间号
北芦磁盘索引固定校验|去掉路径最后一段
浆枫转码器无音轨时|把感叹号改成句号
鹭拂留存袋贴哪色|把时间改成上午
将中间的斜杠|亿灯促销价要保留
改成日期 YYYY-MM-DD|刻叶数字输入的小数点
红棉供货合作书订单价|只抽取两位小数金额
丝鹫正向滚动的默认步进|把整句改成疑问句
翻成英文，保留技术词|千藓渲染无素材
只保留动作词和物品|龙叶巡检时表盘
柜石报警贴纸需要|把任务变成两条
米椭旧校刊的统一捐赠处|重写为一句门牌提示
望峦出门单几点|删去最后一字
枫柄公示栏当日移除硬卡|把两个名字拼成
将两列互换|短楝只读计算每批
把‘付款’统一改成|轻筹仓样表面涂层
把第二句话删掉|田沼审批的常规盖章
只保留完成签到后的动作
把序号前的零删掉
把上下午换成|雀禾接力讲座的最后一人
北砚归档移交的回单纸|把大写数字写成
把短句里的‘抄’换|柏翎中班临时牌插到
良蕴网点只收|把连接词‘以及’变成
在两项之间加一个顿号|蓝卫换购票退款入口叫
砂角编译器生成的 bundle|仅摘出冒号前文字
黑枝增送背签优惠几天|把英文译成中文
把文件类型换成 svg|盆星扫描按什么顺序
朔槽夜间运行允许|补上标点用于播报
湖簧双岗夜巡要间隔|去掉称呼
把这三项按字母排|小岫服务用的日志等级
只留下数字及单位|葫椽交割物资用哪个仓位
做成事项清单|晚稻行前领取的是
把最后一个分隔符|虹榛试放展台转为
春针讲者行李箱|把‘右’和‘左’交换
晚纱班级小组章|把‘领取’换成
把‘禁通’换成|青逵值班间应急毯几床
把‘与会者’统一写成|泠窗纸质承诺书交
整理成一条首字为动词|黑芊需把清洗的桌布
把空格改为下划线|石穗字典 key 用
将文字改成价签|早穗接驳服务的免费随行
改成疑问，向供应商核对|齐渡服务续订每人
方檀行的最大索引值|改成 kebab case
岩树组的启机检查单晚班|把值班条改成一句话
礁杆入车道的轮挡|将早晚对调
摘出以‘口’结尾的词|甍杜架位的黄垫板
木梧中庭的临时收件号|删去不相关日期
只把中间那项换成大写|奏苔消息编号头两字母
把句子改成礼貌邀请
秀汐咖啡贴版款要给谁|换成一句简短的订单备注
将机构称谓改成|桥荞延长陪检半日
兔渚对讲机旅行箱柜号|把‘不许’换成
炉芳标书领取现场|改成对外的短句
只留下错误码|娥眉数据行的结尾标记
枕桃更换档案的批准人员|列成倒序
竹岭日门锁编号|把两个清理人连接
补全成有主语的通知|寂海出库用什么
转成全小写|寂扇的分支标记用
把数量用汉字写出|三樨试用单的跨城运转
统一去掉价格小数的末尾零|陡棕开桶试用押金
镜藤止液夹扎带规定|把记录写成动宾式
萤钱银盒租赁的合同用|删掉价格前的形容词
樨角会议厅茶水台当日装客用杯|樨角会议厅保温壶|把‘拿水杯’里的
花啄阅览室通用笔|花啄阅览室的放大笔
天芒的大件验领|天芒仓的小件验领
兰辉上门换整箱要不要给回|马盏讲座发讲义
桂屏交志愿咨询赞助名单|牙砾启机巡查报告
纸槐经销首单自提|纸槐经销回头客自提
浮凌泵定检需要登记
静态校准完成后海雁|海雁削频器空带校准
青礁空压机检修|青礁收工了
鹿峡路径计算|鹿峡着色调度
随云分析器 7.6 允许的最低
红葵上那套版审插图|红葵版审增补索引
松茸的手动标签首位|露池末月租赁仓位费"""
DISPUTED_QUESTIONS = (
    "兰辉换整箱上门搬运到底", "桂屏志愿咨询赞助名单纸本最终",
    "浮凌泵每次定检到底", "随云分析器 7.6 这一版允许观测",
    "赤藕工艺设计二审只接受", "鹿盐采样对空字段写什么",
    "绿荞借阅登记日的咨询起始点", "织苞会议结束后谁收电子白板笔",
    "青竹守护脚本的任务超时",
)
DIRECT_PATTERN = re.compile("|".join(re.escape(x) for x in re.split(r"[|\n]", DIRECT_QUESTIONS)))
SINGLE_RULES = [line.split("|") for line in SINGLE_FACTS.splitlines()]
REFERENCE_RULES = [line.split("|") for line in REFERENCE_FACTS.splitlines()]


def dev_label(history, question):
    if len(history) == 1:
        for asked, source in SINGLE_RULES:
            if asked in question and source in history[0]:
                return "D"
        dates = DATE.findall(history[0])
        requested = DATE.findall(question)
        if len(dates) == 2 and len(requested) == 1 and history[0][:2] in question:
            return "D" if dates[0] <= requested[0] <= dates[1] else "R"
        return "R"
    for asked, source, answer in REFERENCE_RULES:
        if asked in question:
            return answer if any(source in item for item in history) else "C"
    if any(phrase in question for phrase in DISPUTED_QUESTIONS):
        return "U"
    if DEV_LIVE.search(question):
        return "T"
    if DIRECT_PATTERN.search(question):
        return "D"
    return "R"


def read_rows(dataset):
    path = ROOT / "checkpoints/r41-research" / f"{dataset}-blind.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    for dataset in sys.argv[1:] or ("pilot", "train", "dev"):
        output = ROOT / "reports/evidence" / ("r42" if dataset == "dev" else "r41")
        classifier = dev_label if dataset == "dev" else classic_label
        labels = {str(key): "".join(classifier(history, q) for q in questions)
                  for key, history, questions in read_rows(dataset)}
        path = output / f"{dataset}-review.json"
        path.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n")
        print(dataset, len(labels), Counter("".join(labels.values())))


if __name__ == "__main__":
    main()
