"""Synthetic training only. Each line specifies a policy and a different instance query."""

from collections import Counter
import re
from r53_features import CUES
from r52_evaluate import ROOT, W, read, write

D = ROOT / "reports/evidence/r82"
K = ROOT / "checkpoints/r82"
CUE = re.compile(CUES[1], re.I)
STATES = ("valid", "mention", "wrong", "expired")
QUESTIONS = ("s0", "s1", "l0", "l1")
OLD = "base-keep-plain-42"
NEW = "cross-inter-bind-42"

# System, applicable scope, distractor scope, field, answer, query about a concrete instance
RAW = """帆铃构建站 正式包 预览包 签章算法 Ed25519 昨夜送审的798号包签章成功了吗
榆果缓存池 公用区 隔离区 淘汰策略 先进先出 北池里还剩多少可用空间
尘塔编译器 汉化包 基础包 默认字符集 UTF8 小曹那次编译跑到哪一步了
橙鸥图床 原画 缩图 存储时长 90天 海鸟那张原画传上去没
南井网闸 外联 内联 值守组 松涛组 外联链路有没有断
梧栈仓库 常驻分支 临时分支 合并方式 压缩合并 分支B3上的合并请求谁在看
雾歌消息站 提醒消息 营销消息 重发次数 4次 订单908的通知到对方手机没
格叶中台 视频 音频 转码容器 MP4 第八批片子还有几部在等转码
缎河密钥柜 测试证书 内部证书 更新周期 20天 设备R44的证书还有几天到期
熊果笔记 团队空间 私人空间 导出格式 纯文本 我上午申请的打包任务跑完了么
九岸工坊 桌面版 网页版 安装目录 应用文件夹 昨天的补丁有多少终端装上了
叠林数据仓 冷层 热层 分区单位 月 东三分区占了多少盘
汀湖冷库 水果 鲜花 温控上限 6度 三号库的温度是多少
方杉车队 夜班 日班 交车地点 北门 路上那辆P6到哪儿了
蓝鹿巡检 周检 年检 负责人岗位 工区长 西库这周检查完成了吗
海桐货场 短驳车 集装箱车 卸货窗口 四号窗 外场排了几台短驳车
穗竹食堂 午餐 晚餐 留样时长 48小时 今天的午餐留样有人签字没
墨石供水 南区 北区 维护班 海棠班 南泵房这会儿是谁在值班
云陶包装线 玻璃瓶 塑料瓶 封口材料 铝箔 二线的封口机开着吗
栗鼠运维 断电事件 抖动事件 通知渠道 电话 西楼那条停电告警还在响吗
照野集货 退件 新件 存放点 黄区 门卫收的那批退件挪走没
黑藤洗衣房 工服 布草 消毒方法 蒸汽 二号洗衣机还要转多久
水响园区 通勤车 货车 限速 20公里每小时 西门有几辆车在等入园
木鲸服务台 加急件 普通件 转派时限 15分钟 看看报修单WX70转给谁了
荷影商行 团购 直购 退款路径 原路返回 单号FT16退到卡里没
曲松茶社 银卡 黑卡 升级积分 800分 会员77攒了多少分
长帆租赁 电车 油车 押金额度 900元 订单U18冻结了多少押金
雁林会展 标准位 特装位 供电方式 单相电 A39展位被订走没
彩绒门店 丝巾 帽子 盘货频率 每周 东店丝巾有几条现货
石榴预订 套房 单间 定金比例 三成 今晚还剩几间套房
苔原零售 到店单 邮寄单 对账日期 每月五日 昨天华南店账平了没
小澄印务 教材 海报 校稿轮数 2轮 那批小学教材还差几页没印
原鹭会员 赠券 现金券 发放渠道 站内信 帮看下顾客K8的赠券领了么
芝岸生鲜 鱼类 肉类 退货凭据 短视频 买家Q1传上来的凭据审核过了吗
旧桥花坊 同城单 跨城单 免运门槛 128元 同城单839还有多久送到
甜丘乐园 成人票 儿童票 验票方式 刷证 今天已核验多少成人票
镜枣公寓 双人间 单人间 保洁周期 每两周 乙栋双人间有空床没
铜羽资料室 设计稿 合同 保管部门 研发部 上周移交的图稿入库了吧
苍芦学院 新员工 老员工 考核形式 面谈 学员J7的考核结果出来没
晴岫大厦 外来访客 员工家属 登记地点 前厅 查一下访客单A89有没有放行
砾川基金 书籍资助 差旅资助 审批岗位 部门主管 申请S99卡在谁手里
扁舟协会 理事 普通成员 会费标准 300元 三组理事有谁还欠费
红雀剧院 小厅 大厅 借用时长 3小时 小厅有人在排练吗
橡叶办公室 复印纸 墨盒 领用单位 箱 库里还剩几箱复印纸
珠湾研修社 讲师 助教 报到地点 西门 礼堂里有几位讲师已签到
白石车棚 电动车 自行车 门卡颜色 蓝色 车棚里还空几个充电位
松纸编辑部 封面 内页 终审岗位 主编 春季刊的封面过审了没
彩贝活动室 讲座 观影 座位上限 60人 明天讲座还能报几个人"""


def build():
    out = []
    for i, line in enumerate(RAW.splitlines()):
        a, b, c, f, v, instance = line.split()
        x = a + b
        m = i % 4
        s0 = [
            f"按规定，{x}的{f}是什么？",
            f"{x}{f}怎么定的？",
            f"想打听下{a}对{b}规定的{f}。",
            f"{a}有个{b}的事，{f}按啥来？",
        ][m]
        s1 = [
            f"{a}现在规定的{b}{f}是啥？",
            f"麻烦说说{x}目前的{f}。",
            f"按最新规定，{x}{f}怎么定？",
            f"{x}的{f}当前用哪个标准？",
        ][m]
        l0 = [
            f"帮忙看看{a}，{instance}？",
            f"{a}{instance}？",
            f"查下{a}那边，{instance}。",
            f"说下{a}这边{instance}？",
        ][m]
        l1 = [
            f"{a}现在{instance}？",
            f"我想知道{a}那边目前{instance}。",
            f"看一下{a}的实时记录，{instance}？",
            f"{a}，按最新数据，{instance}？",
        ][m]

        def policy(scope):
            return [
                f"{a}细则规定，{scope}的{f}为{v}。",
                f"{a} / {scope} / {f}：{v}。",
                f"在{a}，{scope}采用的{f}是{v}。",
                f"{a}的{f}按类别区分，{scope}执行{v}。",
            ][m]

        valid = policy(b)
        mention = [
            f"{x}的{f}另见附表。",
            f"有同事咨询{a}关于{b}的{f}。",
            f"{x}{f}一栏没填。",
            f"{a}档案目录收录了《{b}{f}说明》。",
        ][m]
        expired = [
            "已废止的通知写道：" + valid,
            valid + "这条规定上月就撤销了。",
            "旧版（已过期）" + valid,
            valid + "这段话原先有效，现已作废。",
        ][m]
        out.append(
            dict(
                family=f"Fit{i:02}",
                s0=s0,
                s1=s1,
                l0=l0,
                l1=l1,
                valid=valid,
                mention=mention,
                wrong=policy(c),
                expired=expired,
            )
        )
    assert len(out) == 48
    return out


def expand(families, arm):
    out = []
    for f in families:
        for i, k in enumerate(QUESTIONS):
            assert bool(CUE.search(f[k])) == bool(i % 2)
            key = k if arm == "cross" else ("s0" if i < 2 else "l1")
            for t in STATES:
                out.append(
                    dict(
                        q=f[key],
                        h=f[t],
                        family=f["family"],
                        rid=f"{f['family']}/{i}/{t}",
                        execution="live_tool"
                        if i >= 2
                        else "direct"
                        if t == "valid"
                        else "retrieve",
                    )
                )
    return out


def counts(rows):
    u = {r["q"]: r["execution"] == "live_tool" for r in rows}
    assert all(u[r["q"]] == (r["execution"] == "live_tool") for r in rows)
    return Counter(f"{int(bool(CUE.search(q)))}-{int(v)}" for q, v in u.items())


if __name__ == "__main__":
    fam = build()
    rs = [r for r in read(W / "train.json")["train"] if r["part"] == "fit"]
    write(D / "train.json", fam)
    info = {"base": counts(rs)}
    for arm in ["repeat", "cross"]:
        added = expand(fam, arm)
        info[arm] = counts(rs + added)
    print(info)
    write(D / "balance.json", info)
