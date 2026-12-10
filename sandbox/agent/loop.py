# -*- coding: utf-8 -*-
"""loop.py — agent 编排层。这是「沙盒自己会解题」与「脚本预先解好」的分界线。

编排层做六件事，每一件都可被评委独立检查：

  1. 阶段门控     —— 每个阶段只允许一类工具。越界调用被拒并留痕（gate_reject）。
                     这证明 agent 不能跳过侦察直接答题，也不能在 REPORT 阶段偷偷测量。
  2. 编号分配     —— 步骤号由编排层分配，agent 不能自定义，回放才不会错位。
  3. 观察封装     —— 工具输出经 schema.observe 压缩后再交给策略，并附不确定性提示。
  4. 失败升级     —— expect_n 不符时不是「报错退出」，而是进入 RECOVER 阶段，
                     把诊断信息交给策略，让它在受控范围内自救（这是真·恢复）。
  5. 答案审计     —— 提交的每个数字必须在某个证据步骤的输出里真实出现过。
                     这一条让「编一个看起来合理的数」在结构上不可能通过。
  6. 预算与停滞   —— 步数/墙钟上限；同一调用重复三次即判停滞终止。

注意：本层不含任何几何计算。所有数值来自 tools/*，本层只做调度与判定。
"""
import copy
import hashlib
import json
import math
import os
import re
import time

import numpy as np

from core.runtime import TOOLS, _short
from agent import schema as sch

# 阶段固定顺序：EDIT 是必经主干（纯测量题由编排自动 pass 占位，字段保留可审计），
# DIFF 在 EDIT 后由编排层自动算 emit 前后几何 diff，VERIFY 拿 DIFF 的结论对照题卡校验。
#
# EDIT_PLAN 在 EDIT 前强制规划：写层任务 agent 必须先用 plan_edit 把主任务卡按工具白名单
# 分解成 checklist（最后一项必须是 emit），再进 EDIT 按项执行、每完成一项打勾。
# 目的是防两类失败：
#   ① 改完忘 emit —— checklist 最后一项就是 emit，漏不掉；
#   ② 反复做无关 edit —— 同一个 (tool, sids, delta) 签名重复 ≥2 次会被判"空转"，
#      打断并提示回到 checklist 下一个未完成项。左挪 1mm 再右挪 1mm 这种无效 edit
#      对最终成果没影响，但反复做就是死循环，必须打断。
# 纯测量任务（read_only）跳过 EDIT_PLAN，直接进 EDIT，由编排层自动 pass 占位。
PHASES = ["SURVEY", "IDENTIFY", "MEASURE", "EDIT_PLAN", "EDIT", "DIFF", "VERIFY", "REPORT"]
LEGACY_PHASES = ["SURVEY", "IDENTIFY", "MEASURE", "VERIFY", "EDIT", "REVALIDATE", "REPORT"]

# 阶段 → 允许的几何工具。RECOVER 是唯一可跨类诊断的阶段，但也不许提交答案。
#
# EDIT 是写层的编辑阶段：改完必须 emit 落盘。纯测量任务也要走这一阶段，
# 但由编排层自动 pass 占位（edit_skipped=read_only），占位字段进账本可审计 ——
# 不再整段跳过，这样「这题该不该编辑 / 编辑了没有」在账本里是显式可查的。
#
# DIFF 是编排层自动算的确定性阶段：emit 前后各抓一份几何快照逐实体对比，
# 产出结构化 diff 报告塞进账本，不占 agent 的 LLM 轮次。它只报告「改了什么」，
# 不判断「对不对」—— 对不对是 VERIFY 的活。
#
# 写层「落盘就读回」纪律已由 DIFF 接管（af668f3 取代原 REVALIDATE 阶段）：
# emit 写盘的就是内存场景，DIFF 用 emit 后内存快照对比 emit 前快照，即等价于
# 「读回落盘文件再量」。REVALIDATE 的定义（PHASE_TOOLS/PHASE_GOAL/gate）仍保留，
# 作为文档与兼容，但不在 PHASES 序列里、不可达（死代码）。
# 语义范围表用的词。它既给出"每族允许哪些词"，也给出审计要认的"语义标签"集合 ——
# 两处用同一份，才不会出现"范围外的词审计看不见"。
SCOPE_LABELS = ("门", "窗", "落地窗", "无法区分")

# 「这个键等于没填」的占位符。审计有两处要判它（values 是否算交卷、哪些键其实是空的），
# 各写一份词表迟早会漂：T08 就交过 chair_shift_m="未知"，一处认、一处不认，结果判了 OK。
# 统一成一份，且大小写/空白归一后再比。
_PLACEHOLDERS = {
    "", "未知", "无", "待定", "未测", "未测出", "无法确定", "无法测得", "无法判断",
    "none", "null", "n/a", "na", "unknown", "tbd", "—", "-", "?", "？",
}


def _is_placeholder(x):
    """值是不是「等于没填」：None / 空串 / 各类占位词。列表和字典按空不空判。"""
    if x is None:
        return True
    if isinstance(x, str):
        return x.strip().lower() in _PLACEHOLDERS
    if isinstance(x, (list, dict, tuple)):
        return len(x) == 0
    return False

# 「结构类」只读工具：它们的返回是**集合或形状**，同一份返回就意味着同一个问题。
# 换个措辞（items 从 sid 换成指纹、label 换个名）签名会变，但产物一字不差 ——
# 这正是现有「参数相同」检测的盲区。测量类工具不在此列：同一个距离在两个对称面上
# 重复出现是合法的，那里用「有没有新数字」判断更准（见 _note_fresh_numbers）。
STRUCT_TOOLS = {"select", "pick", "clusters", "principal_frame", "parts", "profile",
                "pockets", "levels", "openings", "assembly", "merge", "gaps", "contains"}


def card_field_groups(card_text):
    """从任务卡的「答案字段名」表里抽出必须出现的键，按行分组。

    为什么不把这套键写死在代码里：键名是任务卡的一部分，不是编排层的知识。
    卡片改了、加了新题，这里跟着走；编排层永远不认识「这台机器要交哪些量」。
    只认表格行第一格里用反引号括起来的标识符 —— 正文里的 `C017` 这种不是字段。

    返回 [[key,...], ...]：一行一组。组内是同一类输出（如「三个位置的距门距离」），
    审计报缺口时按组说话，比甩一串散键更容易让人补齐。
    """
    groups = []
    for line in (card_text or "").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = s.split("|")
        if len(cells) < 3:            # 至少要「| 第一格 | 第二格 |」两格内容
            continue
        keys = re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cells[1])
        if keys:
            groups.append(keys)
    return groups


_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
# 「五个位置 / 三个摆放 / 两份产物」：卡里列举几个点，就是要求量几处。
_COUNT_RE = re.compile(r"(?<![0-9])([0-9]+|[一二两三四五六七八九十]+)\s*(?:个|份)\s*"
                       r"(?:位置|摆放|姿态|产物|文件|副本)")


def _cn_int(s):
    """中文数词转整数（只覆盖 1~99，任务卡里够用）。"""
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if "十" in s:
        a, b = s.split("十", 1)
        return (_CN_DIGIT.get(a, 1) if a else 1) * 10 + (_CN_DIGIT.get(b, 0) if b else 0)
    return _CN_DIGIT.get(s, 0)


def card_point_count(card_text):
    """任务卡要求「几个点位 / 几份产物」——只从答案字段表读，不从正文猜语义。

    两个来源，取最大值：
      ① 字段名的编号前缀：`p1_/p2_/p3_x` → 同词干下不同序号有几个（T05 的三个位置）
      ② 字段值说明里的列举语：「五个位置各一项」「3 个摆放」（T02 的五个 d 值）

    为什么编排层要读这个数：T02 的卡要求 5 个位置的相交体积，agent 只量了 d=0 一处就
    advance，后面被「REPORT 只允许 answer」挡住，于是交了一份缺证声明。它不是不会算，
    是没意识到「卡上还有 4 个位置没量」—— 而这句话在卡里是写死的，照读即可。
    读不到（返回 0/1）就整条不生效，不做任何猜测。
    """
    n = 0
    for line in (card_text or "").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = s.split("|")
        if len(cells) < 3:
            continue
        keys = re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cells[1])
        buckets = {}
        for k in keys:
            m = re.match(r"^([A-Za-z]+?)(\d+)_", k)
            # 只认「短词干 + 序号」：`p1_/p2_/p3_` 是点位编号，
            # 而 `state1_/state2_` 说的是两种状态（T08），不是「要量两处」。
            if m and len(m.group(1)) <= 2:
                buckets.setdefault(m.group(1), set()).add(int(m.group(2)))
        for idx in buckets.values():
            if len(idx) >= 2:
                n = max(n, len(idx))
        for m in _COUNT_RE.finditer(cells[2]):
            n = max(n, _cn_int(m.group(1)))
    return n


def _canon_args(args):
    """把调用参数压成可比较的签名：字符串里裹着的 JSON 先解析，列表排序。"""
    def norm(v):
        if isinstance(v, str):
            t = v.strip()
            if t[:1] in "[{":
                try:
                    return norm(json.loads(t))
                except Exception:
                    return t
            return t
        if isinstance(v, dict):
            return tuple(sorted((str(k), norm(x)) for k, x in v.items()))
        if isinstance(v, (list, tuple)):
            return tuple(sorted((norm(x) for x in v), key=repr))
        return v
    try:
        return repr(norm(args))
    except Exception:
        return repr(args)


def _out_fp(obs):
    """返回内容指纹：去掉编排层追加的引导字段后再哈希。"""
    if not obs:
        return None
    t = re.sub(r'"(?:_repeat|_next|_reload|_same_hits|_phase_forced|_label|_ref)"\s*:\s*'
               r'("(?:[^"\\]|\\.)*"|\[[^\]]*\]|\{[^{}]*\})', '"~"', obs)
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]

PHASE_TOOLS = {
    "SURVEY":   {"load", "clusters", "principal_frame"},
    "IDENTIFY": {"select", "principal_frame", "contains", "merge", "gaps", "clusters", "segment", "pick",
                 # 拆部件与看截面：一个实体里到底有几件东西、某高度上截面是什么形状
                 # 顶点高度分层：特征平面（承托面、槽底、插脚区间）只能靠它找
                 "parts", "profile", "pockets", "levels",
                 # 面内缺料：洞口是不是「一个盒子」不重要，重要的是这面墙上哪里没料
                 "openings",
                 # 洞口族：谁挂在洞口上（接触+连通）。识别门窗的第一步不是看形状，是看归属
                 "assembly"},
    "MEASURE":  {"distance", "rank", "section", "segment", "mesh_health",
                 # select 必须在测量阶段可用：测量天然要「先收窄到一组候选，再逐项量」。
                 # 之前只在 IDENTIFY 放行，导致模型在 MEASURE 里想按条件重取子集时被门控拒绝，
                 # 只能反复重切截面 —— 实测 T01 第 1 问就死在这一步（52 轮 STALLED）。
                 "select", "footprint", "clearance", "opening_edge", "pick", "merge", "contains",
                 # 运动层：接触/穿插判定、旋转与平移扫掠；配准
                 "collide", "sweep_rotate", "sweep_translate", "regid2d",
                 # 形状层：截面轮廓、轴向凹坑、顶点分层
                 "profile", "pockets", "levels",
                 # 反解与拟合：理想球的半径、投影面积、按面积反求高度、派生量算术
                 # angle：两个平面/两根轴的夹角（门扇平面 vs 墙面就靠它，法向来自 dominant）
                 "proj_area", "fit_sphere", "solve_section_height", "calc", "angle",
                 # 面内缺料：洞口位置与下沿标高（量「距门多远」「洞口宽高」都要它）
                 "openings",
                 # 洞口族：族的成员清单与接触证据（fill / edge / linked）
                 "assembly",
                 # 区域关系与贴合面积：球在区域内的体积、面接触 vs 边角接触
                 "sphere_region", "contact_area"},
    # EDIT_PLAN：规划阶段，只允许 plan_edit 和 advance_phase。
    # agent 必须先用 plan_edit 把主任务卡按下面的 EDIT 工具白名单分解成 checklist
    # （最后一项必须是 emit），再进 EDIT 逐项执行。这里不放任何几何工具——
    # 规划就是规划，动手是 EDIT 的活，混在一起就退化成「边改边想」。
    "EDIT_PLAN": {"plan_edit", "advance_phase"},
    # answer 在这里也放行：复核本来就可能「最后一次复核就是最后一次确认」，
    # 逼它先跨到 REPORT 才能交卷，实测会变成「不敢交卷 → 反复复核同一个调用 → 停滞」。
    "VERIFY":   {"answer", "distance", "section", "select", "principal_frame", "segment",
                 "mesh_health", "footprint", "clearance", "pick", "contains",
                 "collide", "sweep_rotate", "sweep_translate", "profile", "pockets", "levels",
                 "proj_area", "fit_sphere", "solve_section_height", "calc", "angle",
                 "openings", "assembly", "sphere_region", "contact_area"},
    "EDIT":     {"translate", "stretch_axis", "cut_plane", "rotate_axis", "reopen_round",
                 # 场景级：多份副本（T05「三个独立的房间副本」）、回滚到初始状态、
                 # 方板改圆柱/圆环（T06 方玻璃→圆玻璃、方窗框→圆窗框）
                 "duplicate", "reset", "to_cylinder", "emit",
                 "mesh_health", "footprint", "clearance", "opening_edge", "segment",
                 "select", "pick", "merge", "section", "distance", "gaps", "contains",
                 # 改的过程中要能随时回看形状和碰撞，否则只能「改完再赌一次」
                 "profile", "collide", "sweep_rotate", "sweep_translate", "pockets", "levels"},
    "REVALIDATE": {"load", "clusters", "principal_frame", "select", "pick", "merge",
                   "mesh_health", "footprint", "clearance", "opening_edge",
                   "section", "distance", "rank", "segment", "contains", "gaps",
                   # 复核「有没有撞上」和「形状对不对」必须用只读工具，且必须在读回的文件上做
                   "collide", "sweep_rotate", "sweep_translate", "profile", "pockets", "levels",
                   "proj_area", "fit_sphere", "solve_section_height", "calc", "angle",
                   "openings", "assembly", "sphere_region", "contact_area"},
    # DIFF 是编排层自动算的确定性阶段：编排层在进 DIFF 时自动做 emit 前后对比，
    # agent 不需要调工具，只需读 diff 报告（由 _enter_diff 自动注入账本）。
    # 工具白名单包含 select/pick（允许 agent 主动核查某个变化的实体），但编排层
    # 会直接把 diff 报告注入 ctx，agent 无需自己查。纯测量题 DIFF 也自动 pass。
    "DIFF":     {"select", "pick", "footprint", "calc", "answer"},
    "RECOVER":  {"principal_frame", "clusters", "segment", "select", "gaps", "load", "pick"},
    "REPORT":   {"answer"},
}

# 「定位类」测量工具：调用参数里带位置/对象，换个参数就是换一处量。
# 从 MEASURE 白名单里减掉「问结构」和「纯算术」的那些 —— select 换个 fields 列表、
# calc 换个加数，参数都不同，但它们不构成「又量了一处」。
# 实测：不做这个减法，T02 只量了 1 个 d 值却有 13 处「不同参数」，点数门控完全哑火。
_POINT_TOOLS = (PHASE_TOOLS["MEASURE"]
                - {"select", "pick", "merge", "contains", "calc", "rank",
                   "mesh_health", "profile", "levels", "assembly", "openings"})

# 会改变几何的工具。一旦调用，所有「同参数 = 同结果」的缓存与重复判定都必须失效。
# duplicate / reset / to_cylinder 也算：它们改的是场景或实体本身，不是量一次就完的只读动作。
EDIT_TOOLS = {"translate", "stretch_axis", "cut_plane", "rotate_axis",
              "reopen_round", "duplicate", "reset", "to_cylinder"}

PHASE_GOAL = {
    "SURVEY": "把模型读进来并弄清它由几个互不相连的部分组成。必须先完成，否则后面所有 sid 都无从谈起。",
    "IDENTIFY": "把任务卡点名的每个角色（如椅子/门扇/窗框/画框）用 select 压到唯一命中，"
                "并给该步起 label=角色名。唯一命中会自动登记到「已唯一确定」，之后可直接用 "
                "@角色名.items 引用。压不到唯一就先补判别量（厚度、法向、是否落地、有无洞口），"
                "不要靠「看着像」选一个。",
    "MEASURE": "对已定角色的实体做题目要求的测量，拿到带见证物的数值。",
    "EDIT_PLAN": "写层规划：先用 plan_edit 把主任务卡按 EDIT 工具白名单（translate/stretch_axis/"
                 "cut_plane/rotate_axis/reopen_round/duplicate/reset/to_cylinder + emit）分解成 checklist，"
                 "每项写明「对哪个 sid、用哪个工具、改什么量、目标值是多少」；最后一项必须是 emit。"
                 "规划完 advance_phase 进 EDIT 逐项执行。禁止在这一阶段改几何——动手是 EDIT 的活。",
    "VERIFY": "读 DIFF 给出的「改了什么」结论，对照任务卡判断改得对不对："
              "该变的变没变、不该动的动没动、加宽后窗框是否居中。读层任务则校验测量值自洽。"
              "发现问题就退回 EDIT（写层）或 IDENTIFY（读层判据错），而不是改数字。"
              "编排层会把 DIFF 的 diff 报告注入本轮上下文，直接引用即可。",
    "EDIT": "按任务卡改动几何：translate 整体平移 / rotate_axis 绕指定轴旋转 / "
            "stretch_axis 沿轴分段重映射（加宽、拉高）/ cut_plane 平面切割并封口 / "
            "reopen_round 把方洞改成同面积圆洞 / to_cylinder 把方板改成圆盘或圆环 / "
            "duplicate 复制出多份副本（要几个位置各自独立时）/ reset 回到读入时的初始状态。"
            "每步都会返回改动前后的可核对量。改完必须 emit 落盘。"
            "纯测量任务（题目没有改动几何的要求）也会走到这一阶段，编排层会自动 pass 占位，"
            "你只需 advance_phase 进入 DIFF；不要为了「待在这一阶段」去动一下模型。",
    "DIFF": "编排层已自动算出 emit 前后几何 diff（哪些实体变了、bbox 从多少到多少）。"
            "本轮上下文里有 diff 报告。你只需回看一遍确认理解了改动范围，"
            "然后 advance_phase 进入 VERIFY——对不对是 VERIFY 的活，DIFF 只报告改了什么。",
    "REVALIDATE": "读回刚 emit 的文件，用只读工具重新量一遍改动前后的量（体积、尺寸、开口面积、封闭性、"
                  "距离、接触与扫掠）。禁止在这一阶段继续改几何 —— 只有落盘后的文件被独立量过，编辑才算成立。",
    "RECOVER": "上一步没有给出预期证据。先诊断是判据错了还是参照系错了，再回退重做。"
               "禁止在这一阶段直接给答案。",
    "REPORT": "只调用 answer 提交。values 按任务卡要求的口径填（数值 + 单位 + 参照对象），"
              "evidence 列出支撑每个数值的已完成步骤 id。每个数字都必须能在某个已完成步骤的返回值里"
              "找到（1e-6 相对容差，或与该步骤的展示精度一致），"
              "编排层会逐条核对；编造或改写的数值会被判审计失败。",
}


def _result_sids(out):
    """从任意工具返回里取出「被指认的对象」清单（items / solids / groups[].items / item）。

    用途：判断后来的某一步是不是**补齐了**某次失败当时缺的那几件东西。
    只认里层 dict 的 sid 字段，不猜结构 —— 认不出来的返回空集，宁可不消解。
    """
    if not isinstance(out, dict):
        return set()
    got = set()
    for key in ("items", "solids", "rows", "results"):
        v = out.get(key)
        if isinstance(v, list):
            for it in v:
                if isinstance(it, dict) and it.get("sid"):
                    got.add(it["sid"])
    it = out.get("item")
    if isinstance(it, dict) and it.get("sid"):
        got.add(it["sid"])
    for g in (out.get("groups") or []):
        if isinstance(g, dict):
            for m in (g.get("items") or []):
                if isinstance(m, dict) and m.get("sid"):
                    got.add(m["sid"])
    return got


def _catalog_line(name):
    """工具目录的一行：`名字 —— 描述的第一句（截断）`。

    只列名字时，规划阶段看到的是一个光秃秃的 "duplicate"，它没法判断这是「复制实体」
    还是「复制文件」，于是宁可在 SURVEY 里分三轮簇去「找副本」也不去用它（T05 实测）。
    带上半句描述的成本是每行 20~30 字，换来的是「有这个能力」变成「知道这个能力干什么」。
    """
    desc = (TOOLS.get(name) or {}).get("desc") or ""
    head = re.split(r"[：。；]", desc.strip(), maxsplit=1)[0]
    if len(head) > 34:
        head = head[:34] + "…"
    return "%s — %s" % (name, head) if head else name


def _arg_sids(args):
    """从**已解析**的调用参数里取出被指的 sid 集合（sid / sids 两个键）。

    为什么必须专门写：checklist 打勾靠「这次改的实体」和清单项的 sids 有没有交集。
    早期实现是 `sids_now.update(str(x) for x in v)`，模型用 `@chair.items` 传参时，
    解析结果是 `[{"sid":"C017",...}]`，str(dict) 得到的是 `{'sid': 'C017'}` 这种字符串，
    跟清单里的 "C017" 一个都对不上 —— 于是 T05 做完一步编辑、清单仍是 0/19，
    emit 被门控连拒两次，整题只能交「尚未在副本上平移」。
    """
    out = set()

    def take(v):
        if isinstance(v, str):
            for tok in re.split(r"[\s,\[\]]+", v.strip()):
                tok = tok.strip("\"'")
                if tok:
                    out.add(tok)
        elif isinstance(v, dict):
            if v.get("sid"):
                out.add(str(v["sid"]))
            else:
                take(v.get("sids") or v.get("items") or [])
        elif isinstance(v, (list, tuple, set)):
            for x in v:
                take(x)

    if isinstance(args, dict):
        for k in ("sid", "sids"):
            if k in args:
                take(args[k])
    return out


def _topology_text(diff, limit=2):
    """把拓扑差异写成一句话。只陈述事实与它的后果，不写成「你必须……」的规则。

    这跟 12 个硬拒的区别：硬拒是「你做了不该做的事」，这里是「你刚做的改动让
    这几件对不上了」。前者要模型记住规则，后者它看一眼就知道了。
    """
    parts = []
    for d in diff[:limit]:
        k, wall, sids = d.get("kind"), d.get("wall"), d.get("sids") or []
        who = "、".join(sids)
        if k == "opening_shape":
            parts.append("你刚改的 %s 洞口现在是 %s（rect_fill=%.3f，外接 %.3f×%.3f），"
                         "族里 %s 仍是按矩形洞建的 —— 要它们同形状就得一并改。"
                         % (wall, d.get("now"), d.get("rect_fill") or 0.0,
                            d.get("width") or 0.0, d.get("height") or 0.0, who))
        elif k == "member_lost":
            parts.append("改完之后 %s 不再贴着 %s 的洞口（原来是 fill/edge 成员）——"
                         "确认这是你要的结果，还是漏了一件。" % (who, wall))
        elif k == "member_downgraded":
            det = d.get("detail") or {}
            why = "、".join("%s:%s→%s" % (s, v.get("was"), v.get("now"))
                            for s, v in det.items())
            parts.append("改完之后 %s 与 %s 洞口的关系退化了（%s）——"
                         "它们还在，但不再填满洞口。" % (who, wall, why))
    if len(diff) > limit:
        parts.append("另有 %d 处同类变化。" % (len(diff) - limit))
    return "".join(parts)


def _resolve_reason(f, name, want, n, cur_sids, phase):
    """这一步能否消解失败 f。返回 same_tool / superset / recover_move_on / None。

    抽成纯函数是为了能单测：这四条判据的松紧直接决定「会不会把无关步骤当成补齐」。
    """
    if f.get("resolved"):
        return None
    if f.get("tool") in (None, name) and want is not None and n == want:
        return "same_tool"
    if (f.get("want") is not None and n == f["want"]
            and set(f.get("sids") or ()) <= set(cur_sids)):
        # 换路径补齐：条数到位，且原来已经找到的那几件仍在结果里。
        # 只比条数会把「碰巧也是 3 个」的无关步骤当成消解。
        return "superset"
    if phase == "RECOVER" and want is None:
        return "recover_move_on"
    return None


class AuditError(Exception):
    pass


class Loop:
    def __init__(self, bus, ledger, policy, card_text, card_path, model_path,
                 max_turns=40, wall_budget=180.0, expect_log=None, read_only=False,
                 on_tick=None, grace_turns=None, grace_wall=None):
        self.bus = bus
        # 每轮末尾的回调：只用来出「进行中的画面」（run_agent 里的 live 预览）。
        # 不参与决策、不改场景，异常一律吞掉 —— 渲染失败不该让解题中断。
        self.on_tick = on_tick
        # 只读任务（原话只要求量、不要求改）不该被赶进 EDIT：那一阶段没有任何能用的工具，
        # 模型只能「用嘴交卷」——实测它会输出一段 Markdown 结论、没有工具调用，
        # 编排层只好判成 declare_insufficient。既然一句几何都没改，写层对它是空集。
        self.read_only = bool(read_only)
        # EDIT 必经阶段的占位标记：纯测量任务（read_only）进 EDIT 时编排层自动写
        # 一条 pass 占位进账本，占位字段保留可审计 —— 只写一次。
        self._edit_pass_written = False
        # DIFF 阶段的自动计算标记：进 DIFF 时编排层算一次 emit 前后几何 diff 并注入
        # 账本，门控据此放行。纯测量任务没有 emit，diff 报告为空（changed=[]）。
        self._diff_done = False
        self._diff_report = None
        # EDIT 阶段 emit 前几何快照（进 EDIT 时抓一份，DIFF 阶段作为 before 对比基准）。
        # 初始化为 None：只有真进了 EDIT（非 read_only）才会有值，audit 检查用它区分
        # 「写层任务 EDIT 已进但没 emit」vs「纯测量任务压根没进 EDIT」。
        self._edit_before_snap = None
        self.L = ledger
        self.policy = policy
        self.phases = PHASES
        if getattr(policy, "legacy", False):
            self.phases = LEGACY_PHASES
            if policy.legacy_read_only:
                self.read_only = True
                self.phases = [phase for phase in LEGACY_PHASES if phase != "REVALIDATE"]
        self.card_text = card_text
        self.card_path = card_path
        self.model_path = model_path
        # ---------------------------------------------------- 预算的两层结构
        # max_turns / wall_budget  ：**声明预算**——驱动收口提示、阶段推进、策略里的
        #                            budget_left。agent 在上下文里看到的始终是它。
        # hard_turns / hard_wall    ：**终止预算**——真正硬停 while 循环的判据。
        #                            默认 = 声明预算 * 1.5（至少多给 10 轮 / 60 秒），
        #                            这段超出的就是"容错区"：就差一两轮时不硬停，
        #                            跑完之后由 _end_status 打 BUDGET_OVERRUN 标记
        #                            （不降级成 OK，但也不是纯失败），供事后评估减分。
        # grace_turns / grace_wall  ：外部可显式传入容错轮数/秒数（前端配置用）；
        #                            不传时按上面默认规则算。
        self.max_turns   = int(max_turns)
        self.wall_budget = float(wall_budget)
        if grace_turns is not None:
            self.hard_turns = self.max_turns + int(grace_turns)
        else:
            self.hard_turns = max(self.max_turns + 10,
                                  int(math.ceil(self.max_turns * 1.5)))
        if grace_wall is not None:
            self.hard_wall = self.wall_budget + float(grace_wall)
        else:
            self.hard_wall = max(self.wall_budget + 60.0,
                                 self.wall_budget * 1.5)
        self.expect = dict(expect_log or {})     # step 序号 → 期望候选数（由策略声明）

        self.phase = "SURVEY"
        self.turn = 0
        self.results = {}                        # sid -> 工具原始输出
        self.steps = []                          # 轨迹（含观察摘要与理由）
        self.roles = {}                          # 角色 -> sid
        self.facts = {}                          # 语义事实：sid -> {grounded, kind, thick, ...}
        self.results_memo = []                   # 结构化结果记忆：每步提炼的 {sid, tool, result} 摘要
        self.measurements = []                   # 测量步骤名
        self.failures = []                       # 未消解的失败
        self.gate_rejects = 0
        self.audit_rejects = 0
        self.edits = []                          # 成功的编辑步骤（translate/stretch/cut）
        self._emitted_artifacts = {}
        self.emitted = set()                     # emit 写出的文件（绝对路径）
        self.reloaded = set()                    # 读回并确认是 emit 产物的文件
        # EDIT_PLAN 的 checklist：plan_edit 时写入，EDIT 逐项打勾。
        # 每项 {tool, sids(list), target(str), done(bool)}；最后一项固定是 emit。
        # 空列表 = 还没规划（写层任务在 EDIT_PLAN 门控会被拦）。
        self.edit_checklist = []
        # 已匹配完成的 checklist 下标集合（edit 工具调用命中某项时标记）
        self._edit_done = set()
        # emit 硬门控的拒绝计数：清单未完成占比高时拒 emit，最多拒 EMIT_GATE_MAX 次后放行，
        # 防止"清单没做完就交卷"变成死锁。
        self._emit_gate_rejects = 0
        # 上一次成功落盘时清单打了几项：多产物任务（每个位置一个文件）靠它判
        # 「这次 emit 之后有没有新干活」，而不是拿整体完成率拦中间产物。
        self._done_at_emit = 0
        # 上一次成功落盘时的「同一份东西」签名：(路径, 场景几何指纹, sids)。
        # 用来抓「几何没变、路径没变，却反复 emit 同一个文件」—— 实测 T05 一轮里
        # emit 了 8 次、其中 5 次是同一份，轮次全耗在这上面。
        self._emit_last_sig = None
        self._emit_cur_sig = None
        self._emit_dup_rejects = 0
        # reset 的「未落盘改动」拒绝次数：reset 会静默抹掉还没 emit 的成果，先拦一次说清代价。
        self._reset_rejects = 0
        # EDIT 内的 edit 工具签名计数：同一 (tool, sids, delta) 重复 ≥2 次判空转，
        # 打断并提示回到 checklist 下一个未完成项。这是防「左挪 1mm 右挪 1mm」死循环的核心。
        self._edit_sigs = {}
        self.answer = None
        self.status = "RUNNING"
        self.t0 = time.time()
        self._sig_count = {}
        self._sig_obs = {}          # 同一参数的成功返回：重复只读调用直接复用
        self._sig_out = {}          # 缓存对应的原始返回，用来把新步骤登记进 results
        self._sig_first = {}        # 同一签名的第一次步骤 id：重复时直接告诉它去引用那一步
        self._sig_err = {}          # 同一签名失败时的报错原文：失败调用没有返回可缓存，但要能重放提示
        self._out_seen = {}         # 返回值指纹 -> 首次产生的步骤：抓「换措辞问同一件事」
        self.tool_of = {}           # 步骤 id -> 工具名（引用别名要用：@load → 实际那一步）
        self._closing = False       # 是否已进入收口窗口（预算将尽，必须交卷）
        self._sid_n = 0             # 步骤号计数器（与 turn 解耦）
        self._free = 0              # 已退还的轮次数（重复只读调用不烧预算）
        self._null_rejects = 0      # 「量到了却填 null / 占位符」被拒的次数（最多 2 次，防死锁）
        self._draft_rejects = 0     # 第五道「有数没整理进 values」被拒的次数（与上一条各算各的）
        # 第六道「卡面键不齐」被拒的次数。与上两条分开计：共用一个额度时，
        # 先触发的那条会把另一条的额度吃掉，等于只有一条真正生效（第五道就是这么来的）。
        self._cardkey_rejects = 0
        self.card_fields = card_field_groups(card_text)
        # 任务卡要求几个点位（`p1_/p2_/p3_` 或「五个位置」）。MEASURE 退出时用它
        # 核对「是不是每个点位都量过了」—— T02 只量 1 个 d 值就推进，最后交了缺证。
        # 读不到（0/1）就整条不生效：宁可不拦，也不替 agent 决定该量几处。
        self.card_points = card_point_count(card_text)
        self._points_rejects = 0
        # 「第一次报缺证先拦一次」的标记：写层任务一次都没动手时，先让它试一次编辑原语。
        self._insuf_nudged = False
        # 审计总拒绝上限：真正该卡住重试的是**预算**，不是次数。固定 3 次会把「已经在一版一版
        # 收敛」的答案判死（2026-11-29 T03：每轮被拒集合 6→4→2 项，却只用掉 41/180 轮）。
        # 留这个绝对上限只为防「改一版退半步」的死循环，正常跑不到。
        self._audit_reject_max = 8
        self.closing_note = None    # 收口提示（进上下文，也进账本）
        self.plan_note = None       # 规划收紧提示（清单没变就别重发，进上下文）
        self._last_plan_sig = None  # 上一次 plan_edit 的清单签名（判"清单没变"）
        self._last_select = None    # 上一步 select 的命中集合（判断"换条件有没有换来新信息"）
        self._loaded = {}           # 已读过哪些模型文件（重复 load 不重算，也不清去重计数）
        # 「这一步到底带回了新数字吗」—— 换参数而不换判据的打转，签名完全相同那条抓不到。
        # 实测 T01 第 1 问在旋转副本上就是这样耗掉 60 轮的：op_w1b / op_final / op_final2 /
        # op_o005 换着名字反复查同一面墙，每次的参数都不一样，返回的数一字不差。
        self._seen_nums = set()     # 本次运行已出现过的量（1e-6 归并）
        self._meas_fresh = []       # 每个测量步骤带回的新量个数
        self._forced_from = set()   # 已被预算纪律代为推进过的阶段
        self.forced = 0             # 代为推进的次数（进报告，不藏）
        self._spin = 0              # 连续「没有带回新东西」的步数（换皮重问、命中缓存都算）
        self._readonly_in_edit = 0  # EDIT 里连续只读的步数（一直不动手就提醒 emit）
        # EDIT 空转硬拒：判据是「同一问再问一遍」而不是「读了几步」。
        # 键 = (工具, 参数, 场景几何指纹)：三样都一样时返回必然一字不差。
        # 见 _dispatch 里的长注释 —— 按步数判会误杀「动手前的侦察」。
        self._edit_reads = {}       # 签名 -> 那次调用的步骤 id（用于在提示里指认）
        self._edit_ro_max = 3       # 拒 3 次后放行：最坏情况退化成只提醒，不会把题卡死
        self._edit_ro_rejects = 0
        self.role_evidence = []     # 每个「唯一命中」角色附带的判据反例覆盖
        self.families = {}          # 洞口族：族 id -> {wall, facts, label_scope}（审计依据）
        self.assembly_steps = []    # 算出族的那些步骤 id（语义标签必须引用它们）

    # ------------------------------------------------------------ 对外

    def run(self):
        self.L.append("agent_start", {
            "card": self.card_path, "model": self.model_path,
            "phases": self.phases, "gates": {k: sorted(v) for k, v in PHASE_TOOLS.items()},
            "max_turns": self.max_turns, "hard_turns": self.hard_turns,
            "wall_budget": self.wall_budget, "hard_wall": self.hard_wall,
            "policy": getattr(self.policy, "kind", "?"),
            "read_only": self.read_only,
            "tools_visible": [t["function"]["name"] for t in sch.full_specs()],
        })
        # 终止判据用 hard_turns / hard_wall（含容错区），声明值 max_turns / wall_budget
        # 仅用于收口提示与策略里的 budget_left —— 后者让 agent 以为"还剩 15% 轮"就交卷，
        # 但硬停要等到 1.5× 之外，这就是"就差一两轮不至于白跑"的容错区。
        while self.turn < self.hard_turns and self.status == "RUNNING":
            if time.time() - self.t0 > self.hard_wall:
                self._finish("TIMEOUT")
                break
            self._maybe_close()
            self.turn += 1
            try:
                act = self.policy.decide(self.context())
            except StopIteration:
                self._finish(self._end_status("POLICY_EXHAUSTED"))
                break
            if act is None:
                self._finish("POLICY_EXHAUSTED")
                break
            self._dispatch(act)
            if self.on_tick is not None:
                try:
                    self.on_tick(self)
                except Exception:
                    pass
        if self.status == "RUNNING":
            self._finish(self._end_status("BUDGET_EXHAUSTED"))
        return self.report()

    # ------------------------------------------------------------ 上下文

    # 测量类工具的返回里，这些键才是「结论」；其余是过程量或噪声。
    NUM_KEYS = ("value", "distance", "angle_deg", "acute_deg", "area", "volume",
                "dot", "clearance", "gap", "width", "height", "depth", "shift")
    NOISE_KEYS = {"n", "ntri", "edge_pairs_evaluated", "share_a", "share_b", "k", "idx", "unit"}

    def _draft_board(self, limit=12):
        """把「已经量到的数」摆成一张可交付的草稿板。

        针对的是最贵的一类失败：**算对了没交**。live_1126_103948 把三道 distance
        （0.6965 / 2.2767 / 3.8019）和一次 angle（acute_deg=65）都量出来了，
        交卷时这几个键全填 null，unknowns 还写着「工具未返回可用数值」。
        原因不是它不肯填：那些数字已经滑出「最近观察」窗口，总览表里只有步骤名和工具名，
        不含数值 —— 它在组装答案的那一刻手里真的没有这些数。

        草稿板只做搬移：哪一步、什么工具、量出了哪些键值。不做语义判断，
        也不替它决定哪个数填哪个键（那是它的活，也是审计要认的东西）。
        """
        rows = []
        # 编辑之后，编辑前的测量就不再描述现在的几何了 —— 但草稿板把它们并列摆着，
        # 模型会看到「原始中心 5.30」和「现在的中心 5.80」两个数，判定「账本自相矛盾」
        # 然后放弃（T05 报缺证的理由之一就是这一条）。这里给编辑前的行打标，
        # 让「两个数都对、只是描述不同时刻」变成看得见的事实。
        last_edit = -1
        for i, st in enumerate(self.steps):
            if st.get("tool") in EDIT_TOOLS:
                last_edit = i
        pos = {st.get("id"): i for i, st in enumerate(self.steps)}
        for sid in self.measurements[-limit:]:
            st = next((x for x in reversed(self.steps) if x.get("id") == sid), None)
            if not st:
                continue
            pairs, seen = [], set()
            for m in re.finditer(r'"([a-z_][a-z0-9_]*)"\s*:\s*(-?\d+(?:\.\d+)?)', st.get("obs") or ""):
                k, v = m.group(1), m.group(2)
                if k in self.NOISE_KEYS or (k, v) in seen:
                    continue
                seen.add((k, v))
                pairs.append((k, v))
            if not pairs:
                continue
            # 结论量排前面：模型一眼要看到的是 value / acute_deg，不是 witness 的坐标分量
            pairs.sort(key=lambda kv: 0 if kv[0] in self.NUM_KEYS else 1)
            rows.append("  %s  %s(%s) → %s%s" % (
                sid, st.get("tool"), (st.get("args") or "")[:60],
                ", ".join("%s=%s" % kv for kv in pairs[:5]),
                "   ← 编辑前测的，现在的几何可能已经不同"
                if 0 <= pos.get(sid, -1) < last_edit else ""))
        if not rows:
            return None
        return ("你已经量到这些数（工具原样返回，直接引用，不要重算、不要凭记忆写）：\n"
                + "\n".join(rows))

    def _has_numbers(self):
        """本次运行是否真的量出过数（有测量步骤、且其观察里带数值）。"""
        return any(s.get("id") in self.measurements and re.search(r":\s*-?\d", s.get("obs") or "")
                   for s in self.steps)

    def _maybe_close(self):
        """收口窗口：预算将尽时，把「继续取数」和「交卷」的收益差写在明处。

        实测最贵的一类失败不是算错，而是**算对了没交**：T06 已经量到净宽 6.0，
        然后在剩余 40 轮里反复复核，最后 99/100 用完、状态 BUDGET_EXHAUSTED，
        答案里一个数都没有。终局是「什么也没交」，而它手里其实有数。
        所以到了窗口就明确说：现在唯一会改变结果的动作是交卷。
        阶段一并推到 VERIFY（那里 answer 是放行的）—— 这不是替它思考，是把
        「还剩多少预算」这个它看不见的事实告诉它。
        """
        if self._closing or self.answer is not None:
            return False
        # 回放录制的验收链不能被预算启发式扰动：那 9 条记录的意义是「同一串决定
        # 必然得到同一个结果」。回放本来就不吃模型，也不该吃收口提示。
        if getattr(self.policy, "kind", "") == "recorded":
            return False
        # 一步测量都没有的时候不催交卷：那不是「算对没交」，是还没开始算。
        # 催它只会得到一份空答案，反而把 BUDGET_EXHAUSTED 变成 AUDIT_FAILED。
        if not self.measurements:
            return False
        left_turn = self.max_turns - self.turn
        left_time = self.wall_budget - (time.time() - self.t0)
        # 下限取 4 而不是 6：小预算（10 轮）下取 6 会在第 4 轮就催交卷，
        # 那不是收口，是中途打断。真实 bench 是 100 轮，窗口落在第 85 轮。
        near = (left_turn <= max(4, int(self.max_turns * 0.15))
                or left_time <= max(20.0, self.wall_budget * 0.15))
        if not near:
            return False
        self._closing = True
        before = self.phase
        # EDIT 不动：改完必须 emit，跑到一半收口等于什么都没做。
        # 写层任务（非 read_only）若 EDIT 还没进过，收口先推到 EDIT（不是 VERIFY），
        # 避免绕过写层直接交卷。纯测量任务（read_only）正常推到 VERIFY。
        # EDIT_PLAN 也推到 EDIT：预算将尽时规划已来不及，直接进 EDIT 改几何 + emit。
        if before in ("SURVEY", "IDENTIFY", "MEASURE", "RECOVER", "REVALIDATE", "EDIT_PLAN"):
            if self.read_only or self._edit_before_snap:
                self.phase = "VERIFY"
            else:
                # 写层任务：EDIT 还没进过，收口先到 EDIT 让 agent 改几何再 emit
                self.phase = "EDIT"
        self.closing_note = (
            "收口窗口：只剩 %d 轮 / %.0f 秒。从现在起，**取数不再改变结论** ——"
            "把已经量到的写进 answer.values（每个数都要能指到某个步骤），"
            "确实没量出来的写进 unknowns 并说明缺什么；已经有数却写 null 会被判「不算交卷」。"
            "如果还有一步没做完，先用一句话判断它会不会改变某个数：不会，就现在交卷。"
            % (left_turn, max(0.0, left_time)))
        board = self._draft_board()
        if board:
            self.closing_note += "\n" + board
        self.L.append("closing_window", {"from": before, "to": self.phase,
                                         "left_turn": left_turn,
                                         "left_s": round(max(0.0, left_time), 1)})
        return True

    def context(self):
        allowed = PHASE_TOOLS.get(self.phase, set())
        return {
            "turn": self.turn,
            "phase": self.phase,
            "goal": PHASE_GOAL[self.phase],
            # budget_left：声明预算剩余（非负），agent 用它感知「该收口了吗」。
            # 声明预算耗尽后为 0，不再往下掉成负数（负数会误导它以为已经超时摆烂）。
            "budget_left": max(0, self.max_turns - self.turn),
            # budget_hard_left：距硬停还剩多少轮（含容错区），agent 用它知道「还能跑多久」。
            # 超声明预算后仍是正数 —— 这正是容错区：声明已尽，但没到硬停。
            "budget_hard_left": self.hard_turns - self.turn,
            "closing": self.closing_note,
            # 规划收紧提示：清单没变就别重发，直接 advance_phase。
            # 只在 EDIT_PLAN 阶段且上次重发过同一份清单时给，避免污染其他阶段。
            "plan_note": (self.plan_note if self.phase == "EDIT_PLAN" else None),
            # 复核与报告阶段常驻一张「已量到的数」：交卷时最需要的就是它。
            # 只在这两个阶段给，是因为识别/测量阶段的任务是「找下一个量」，
            # 提前贴出来会让它以为已经够了、跳过本该做的测量。
            "measured": (self._draft_board(limit=14)
                         if self.phase in ("VERIFY", "REPORT") else None),
            "elapsed_s": round(time.time() - self.t0, 2),
            # 点位进度：卡上要求几个点位、已经量了几处。这是事实，不是判断 ——
            # 实测 T02 只量了 5 个 d 值里的 1 个就进 REPORT，报告里写「五个位置」，
            # 但它从头到尾没看见过「要求 5 / 已量 1」这句话。
            "points_note": self._points_note(),
            "card": self.card_text,
            "model": self.model_path,
            "tools": [t["function"]["name"] for t in sch.tool_specs(only=allowed)],
            # 规划阶段要看到**整个项目**的工具目录，否则会基于「看不见的能力」下结论。
            # 实测 T08：进来时在 EDIT_PLAN，API 只发了 plan_edit / advance_phase / answer 三个
            # 工具定义，它据此写进缺证理由「当前工具集没有连续碰撞检测能力」——
            # 而 sweep_rotate 明明就在目录里，只是本阶段不放行。它没有说错，是它真的看不到。
            # 这里只把名字作为文本给出（不改门控、不改 API 的下发集合），并在标题里说清
            # 「本阶段不能调，规划时按它分解」，避免它以为现在就能调。
            "tools_catalog": ([_catalog_line(t["function"]["name"])
                               for t in sch.tool_specs()]
                              if self.phase == "EDIT_PLAN" else None),
            "steps": self.steps,
            "last": self.steps[-1] if self.steps else None,
            "roles": self.roles,
            "facts": self.facts,
            "memo": self.results_memo,
            "measurements": self.measurements,
            # DIFF 报告只在 DIFF/VERIFY 阶段给：DIFF 阶段让 agent 确认改了什么，
            # VERIFY 阶段让 agent 对照任务卡判断改得对不对。
            "diff_report": (self._diff_report
                            if self.phase in ("DIFF", "VERIFY") else None),
            # EDIT_PLAN/EDIT 阶段把 checklist 进度带出来：EDIT_PLAN 让 agent 看到自己规划的
            # 清单，EDIT 阶段让它看到"还有哪几项没做"——这是防反复改无关内容的锚点。
            "checklist": (self._checklist_progress()
                          if self.phase in ("EDIT_PLAN", "EDIT") else None),
            "failure": next((f for f in reversed(self.failures) if not f.get("resolved")), None),
            "board": {
                "n_steps": len(self.steps),
                "n_unique_selections": sum(1 for s in self.steps
                                           if s.get("tool") == "select" and s.get("n") == 1),
                # 全量枚举类的问题（「一共有几个/每个实体多大」）没有要压到唯一命中的角色，
                # 它的「知道在量什么」等于「全集已确认」：一次 select/pick 返回的条数
                # 正好等于场景里的实体数。没有这一条，这类问题会永远卡在 IDENTIFY。
                "n_whole_set": (sum(1 for s in self.steps
                                    if s.get("tool") in ("select", "pick")
                                    and s.get("n") and len(self.bus.scene) > 1
                                    and s["n"] >= len(self.bus.scene))
                                if getattr(self, "bus", None) is not None else 0),
                "n_measurements": len(self.measurements),
                "n_open_failures": sum(1 for f in self.failures if not f.get("resolved")),
            },
        }

    # ------------------------------------------------------------ 动作分发

    def _dispatch(self, act):
        # 参数不是合法 JSON：这是一个可当场修正的机械错误，记一步、不动阶段、不改状态。
        # 之前这里会走 declare_insufficient，等于把「格式写错」判成「证据不足」，
        # 一次笔误就让整道题白跑（实测 A/B 里就丢过一次 OK）。
        if act.get("tool") == "__invalid_args__":
            self.steps.append({"id": "s%d" % self.turn, "phase": self.phase,
                               "tool": "（参数非法）", "error": act.get("why", "")[:300],
                               "hint": "参数要写成合法 JSON：字符串带引号、对象之间带逗号、"
                                       "列表用方括号。改完重发同一个调用即可。"})
            self.L.append("bad_args", {"turn": self.turn, "why": act.get("why", "")[:300]})
            return

        name = act.get("tool") or act.get("action")
        why = act.get("why", "")
        if name == "advance_phase":
            self._advance(why)
            return
        if name == "declare_insufficient":
            # 写层任务一次都没动过手就报缺证 —— 先拦一次。
            # 动机：T05 卡写着「使用三个独立的房间副本」，模型把它读成「文件里应该已有三份」，
            # 分簇找了三轮没找到，就直接报「副本不存在，无法规划」—— 而 duplicate / reset
            # 就在工具目录里，它一次都没试。缺的通常不是证据，是「现场造出需要的结构」。
            # 只拦一次：确实做不到的（工具确实缺原语）第二次照原样放行，并保留它的理由。
            if (not self.read_only and not self.edits and not self.emitted
                    and not self._insuf_nudged):
                self._insuf_nudged = True
                self.steps.append({
                    "id": "s%d" % self.turn, "phase": self.phase, "tool": "declare_insufficient",
                    "rejected": True, "why": why,
                    "obs": "这次「缺证」没有采纳（只拦一次）：本题要求改动几何，但本次运行还"
                           "**没有调用过任何编辑原语、也没有落盘**。缺的常常不是证据，而是"
                           "「现场造出需要的结构」——需要一份副本就 duplicate，需要回到干净状态"
                           "就 reset，需要改形状就 translate / stretch_axis / rotate_axis / "
                           "cut_plane / reopen_round / to_cylinder。写层工具目录见本阶段上下文。"
                           "先动手试一次再判断；确实做不到，就再报一次缺证，并写明是哪个工具、"
                           "哪一步做不到、缺的是哪种几何能力。",
                })
                self.L.append("insufficient_nudged", {"reason": why[:300]})
                return
            self.L.append("declare_insufficient", {"reason": why,
                                                   "missing": act.get("missing", [])})
            self.status = "INSUFFICIENT_EVIDENCE"
            self.insufficient = {"reason": why, "missing": act.get("missing", [])}
            return
        if name == "plan_edit":
            self._handle_plan_edit(act)
            return
        if name is None:
            self.L.append("policy_noop", {"act": _short(act, 400)})
            return
        allowed = PHASE_TOOLS.get(self.phase, set())
        if name not in allowed:
            self.gate_rejects += 1
            self.L.append("gate_reject", {"phase": self.phase, "tool": name,
                                          "allowed": sorted(allowed), "why": why})
            self.steps.append({"id": "gate", "phase": self.phase, "tool": name,
                               "rejected": True, "why": why,
                               "obs": "阶段 %s 不允许调用 %s；可用：%s" % (self.phase, name, sorted(allowed))})
            return
        if name not in TOOLS:
            self.L.append("policy_error", {"error": "未注册工具 %s" % name})
            return
        # reset 会把「还没落盘」的改动一并抹掉 —— 这个动作能把整道题作废，代价得先摆在眼前。
        # 实测 T07#2：110 轮里 reset 了 9 次，正方体拉高做了 11 遍、球一次都没切，最后交了 6 个
        # null。它不是不知道要回原始态（T07 确实要求「两个编辑各自从原始副本开始」），是不知道
        # reset 会把它刚做完、还没 emit 的那一半一起丢掉 —— 于是「reset 回干净态切球」变成了
        # 「reset 把正方体也清了 → 重拉 → 又 reset」，永远停在第一件事上。
        # 只拒 1 次：真要丢弃重来时原样再调一遍就放行，不做硬锁。
        if name == "reset" and self._reset_rejects < 1:
            lost = self._unemitted_changes()
            if lost:
                self._reset_rejects += 1
                self.gate_rejects += 1
                what = "、".join("%s(%s)" % (t, s) for t, s in lost[:4])
                more = "" if len(lost) <= 4 else " 等 %d 处" % len(lost)
                self.L.append("reset_reject", {"lost": lost,
                                               "emitted": sorted(self.emitted)})
                self.steps.append({
                    "id": "gate", "phase": self.phase, "tool": "reset",
                    "rejected": True, "why": "有未落盘的几何改动",
                    "obs": "这次 reset 会连**还没落盘**的改动一起丢掉：本次运行已做过 %s%s，"
                           "而它们之后没有成功 emit 过（已落盘：%s）。"
                           "如果目的是「改完这一个、回到原始态做另一个」，先把当前成果 emit 出去，"
                           "再 reset —— reset 只回滚内存场景，已落盘的文件不受影响。"
                           "如果确实要丢弃这些改动重来，原样再调一次 reset 就放行。"
                           % (what, more,
                              "、".join(sorted(os.path.basename(p) for p in self.emitted)) or "无")})
                return
        if name == "emit" and isinstance(act.get("args"), dict):
            a_ = act["args"]
            path_ = a_.get("path")
            if path_:
                sig = (str(path_), self._scene_fp(), tuple(sorted(_arg_sids(a_))))
                self._emit_cur_sig = sig
                # 同一份东西再写一遍：路径、几何、sids 全都没变。
                # 不拦的话 agent 会把「落盘」当成进度 —— T05 一轮 43 个 EDIT 步里有 8 次 emit，
                # 5 次是同一个文件。写盘不产生新证据，也不会让清单打勾，唯一作用就是烧轮次。
                # 只拒 2 次：确实存在「内容一样但要重新覆盖」（比如上一次写坏了）的情况，
                # 也给「卡里要求的产物就是这一份」留出口。
                if sig == self._emit_last_sig and self._emit_dup_rejects < 2:
                    self._emit_dup_rejects += 1
                    self.gate_rejects += 1
                    pend = [i for i in range(len(self.edit_checklist))
                            if i not in self._edit_done
                            and self.edit_checklist[i].get("tool") != "emit"]
                    nxt = ""
                    if pend:
                        it = self.edit_checklist[pend[0]]
                        nxt = "清单里下一项还没做：%s(sids=%s)。" % (
                            it["tool"], ",".join(it["sids"]) or "—")
                    self.steps.append({
                        "id": "gate", "phase": self.phase, "tool": "emit",
                        "rejected": True,
                        "why": "与上次落盘完全相同（同一路径、几何未变）",
                        "obs": "这一版和上一次落盘是**同一份东西**：路径相同、几何一点没变、"
                               "sids 也相同。重写同一个文件不会产生新证据，也不会让清单打勾。"
                               + nxt +
                               "要么先做改动，要么直接 answer 收卷。第 %d 次拒绝，"
                               "再拒 %d 次后放行。" % (self._emit_dup_rejects,
                                                     2 - self._emit_dup_rejects)})
                    self.L.append("emit_dup_reject", {"path": str(path_),
                                                      "rejects": self._emit_dup_rejects})
                    return
        # emit 硬门控（方案 1）：清单未完成占比高时拒 emit，最多 EMIT_GATE_MAX 次后放行。
        # 动机：T06 三轮 agent 都只做"加宽到 6.0"就 emit（跳过最难的 reopen_round 和整个 5.4
        # 阶段），软提示拦不住 —— 它选择无视、直接交卷。硬拦 1-2 次逼它回头补，但设上限防死锁
        # （清单里有的项确实做不了，无限拒绝会卡死）。
        if name == "emit" and self.edit_checklist:
            done_n = len(self._edit_done)
            total_n = len(self.edit_checklist)
            # emit 本身是清单最后一项，扣掉后剩下的"该做的活"
            work_n = max(0, total_n - 1)
            # 多份产物的任务（清单里有 ≥2 个 emit，如「三个位置各一个文件」）不能用
            # 「整体完成一半」当门槛：做完第一份就落盘是题目要求的动作，拦下来等于
            # 不许交中间产物。这类清单改用「自上次落盘以来有没有新改动」判。
            n_emit = sum(1 for it in self.edit_checklist if it.get("tool") == "emit")
            if n_emit >= 2:
                need = 1 if done_n > self._done_at_emit else work_n * 0.5
            else:
                need = work_n * 0.5
            if work_n > 0 and done_n < need and self._emit_gate_rejects < 2:
                self._emit_gate_rejects += 1
                pending = [i for i in range(total_n) if i not in self._edit_done]
                # 顺序很重要：清单里「改几何」和「体检」是混排的，而 agent 倾向从**第一项**
                # 开始响应 —— 实测 T07#2，门控说「还差 mesh_health(C001)、select(C001)、
                # cut_plane(C000)、mesh_health(C000)」，它就回去把 C001 的 mesh_health 重复
                # 做了 20 次，而真正没做的那件事（切球）在第三位，110 轮里一次都没被执行。
                # 改几何是不可替代的（不切就是没切），体检随时可以补 —— 所以先点改几何的。
                geo = [i for i in pending if self.edit_checklist[i].get("tool") in EDIT_TOOLS]
                oth = [i for i in pending if i not in geo]
                pending = geo + oth
                pend_desc = "、".join("%s(sids=%s)" % (self.edit_checklist[i]["tool"],
                                                      ",".join(self.edit_checklist[i]["sids"]) or "—")
                                      for i in pending[:4])
                geo_desc = "、".join("%s(sids=%s)" % (self.edit_checklist[i]["tool"],
                                                     ",".join(self.edit_checklist[i]["sids"]) or "—")
                                     for i in geo)
                self.gate_rejects += 1
                self.steps.append({"id": "gate", "phase": self.phase, "tool": "emit",
                                   "rejected": True,
                                   "why": "清单未完成 %d/%d 项就尝试落盘" % (done_n, work_n),
                                   "obs": "已完成 %d/%d 项（%d 项工作，emit 是最后一项）。"
                                          "还差：%s。"
                                          "%s"
                                          "回去做完这些再 emit —— "
                                          "只做完一半就落盘，提交的模型缺另一半改动，"
                                          "复核会被审计驳回。这是第 %d 次拒绝，再拒 %d 次后强制放行"
                                          % (done_n, work_n, len(pending), pend_desc,
                                             ("其中 %d 项是**改几何**的（%s）—— 这几项没做，"
                                              "交上去的模型就缺这块改动，补不了；"
                                              "体检类步骤等改完统一做一遍即可。"
                                              % (len(geo), geo_desc)) if geo else "",
                                             self._emit_gate_rejects, 2 - self._emit_gate_rejects)})
                self.L.append("emit_gate_reject",
                              {"done": done_n, "work": work_n, "pending": pending,
                               "rejects": self._emit_gate_rejects})
                return
        self._call(name, act.get("args") or {}, why, act.get("expect_n"),
                   act.get("label"), act.get("alias"))

    def _handle_plan_edit(self, act):
        """EDIT_PLAN 阶段：agent 用 plan_edit 提交 checklist。

        checklist 是 agent 把主任务卡按 EDIT 工具白名单分解出来的执行计划，
        每项 {tool, sids, target}，最后一项必须是 emit。编排层只做搬移和最小校验：
          - 每项必须有 tool，且 tool 在 EDIT 白名单里（emit 必须在最后一项）；
          - 不校验 target 对不对 —— 那是 agent 的规划能力，编排层不替它思考；
          - 重复 plan_edit 会覆盖前一份（agent 改主意时允许重规划）。
        """
        items = act.get("checklist") or act.get("args", {}).get("checklist") or []
        if not isinstance(items, list) or not items:
            self.steps.append({"id": "s%d" % self.turn, "phase": self.phase,
                               "tool": "plan_edit", "error": "checklist 为空",
                               "hint": "checklist 必须是非空数组，每项 {tool, sids, target}，"
                                       "最后一项 tool 必须是 emit。"})
            self.L.append("plan_edit_rejected", {"why": "checklist 为空", "turn": self.turn})
            return
        allowed = PHASE_TOOLS.get("EDIT", set())
        # 校验：每项 tool 必须在 EDIT 白名单里；最后一项必须是 emit
        for i, it in enumerate(items):
            tool = (it or {}).get("tool")
            if tool not in allowed:
                self.steps.append({"id": "s%d" % self.turn, "phase": self.phase,
                                   "tool": "plan_edit",
                                   "error": "第 %d 项 tool=%r 不在 EDIT 白名单" % (i, tool),
                                   "hint": "工具必须是：%s" % ", ".join(sorted(allowed))})
                self.L.append("plan_edit_rejected",
                              {"why": "第 %d 项 tool=%r 非法" % (i, tool), "turn": self.turn})
                return
        last_tool = (items[-1] or {}).get("tool")
        if last_tool != "emit":
            self.steps.append({"id": "s%d" % self.turn, "phase": self.phase,
                               "tool": "plan_edit",
                               "error": "最后一项 tool=%r，必须是 emit" % last_tool,
                               "hint": "改完几何必须 emit 落盘，否则 advance_phase 会被门控拒。"
                                       "把 emit 放在 checklist 最后一项。"})
            self.L.append("plan_edit_rejected",
                          {"why": "最后一项不是 emit", "turn": self.turn})
            return
        # 规范化：每项补 done=False，sids 统一成 list
        norm = []
        for it in items:
            sids = it.get("sids") or []
            if isinstance(sids, str):
                sids = [sids]
            norm.append({"tool": it["tool"], "sids": sids,
                         "target": it.get("target") or "", "done": False})
        # 收紧：清单没变就别重发。重复 plan_edit（同一份清单）是幂等的，
        # 但会无谓烧轮 —— 实测 T06 在 EDIT_PLAN 把同一份 7 项清单重发 15 次才 advance。
        # 给 agent 一句"清单没变就直接 advance_phase"的提示，让它停下来推进而不是重发。
        sig = self._plan_sig(norm)
        if self._last_plan_sig is not None and sig == self._last_plan_sig:
            self.plan_note = (
                "规划未变化：这份 checklist 和上一份完全相同（%d 项）。"
                "你已经在 EDIT_PLAN 里规划好了，直接调用 advance_phase(reason=\"规划完成\") "
                "进 EDIT 开始执行，不要重发同一份 plan_edit —— 重发不产生任何新东西，"
                "只会浪费轮次。" % len(norm))
            self.L.append("plan_unchanged", {"n_items": len(norm), "turn": self.turn})
            # 仍覆盖清单（幂等），但不重复写 plan_edit 事件；把提示带进上下文。
            self.edit_checklist = norm
            self._edit_done = set()
            return
        self._last_plan_sig = sig
        self.plan_note = None
        self.edit_checklist = norm
        self._edit_done = set()
        self.L.append("plan_edit", {"n_items": len(norm), "checklist": norm,
                                    "turn": self.turn})

    @staticmethod
    def _plan_sig(norm):
        """checklist 的结构签名：只对 tool+sids（顺序敏感的稳定序列化）。

        不含 target —— target 是 agent 用自然语言描述"这一步要干什么"，重述时措辞会抖
        （实测同一份 13 项清单，两次提交 target 措辞不同，签名比对被误判为"清单变了"）。
        结构（每项用什么工具、作用于哪些实体）才是"清单没变"的判据；
        措辞差异不该让 agent 重发一份本可复用的计划。
        """
        import hashlib
        parts = []
        for it in norm:
            parts.append("%s|%s" % (it.get("tool"),
                                    ",".join(str(s) for s in it.get("sids", []))))
        return hashlib.md5("\n".join(parts).encode("utf-8")).hexdigest()

    def _checklist_progress(self):
        """EDIT_PLAN/EDIT 阶段渲染 checklist 进度给 agent 看。

        EDIT_PLAN 还没规划时返回 None；规划了显示清单（全未勾）。
        EDIT 阶段显示清单 + 已完成标记，agent 一眼能看到下一个该做什么。
        """
        if not self.edit_checklist:
            return None
        lines = []
        for i, it in enumerate(self.edit_checklist):
            mark = "✓" if i in self._edit_done else "☐"
            sids = ",".join(it["sids"]) if it["sids"] else "—"
            lines.append("  %s [%d] %s(sids=%s): %s"
                         % (mark, i, it["tool"], sids, it["target"]))
        done_n = len(self._edit_done)
        total = len(self.edit_checklist)
        lines.append("  进度：完成 %d / %d。下一个未完成项见 ☐ 标记。" % (done_n, total))
        return "\n".join(lines)

    def _next_checklist_hint(self):
        """给一句「下一个未完成项是啥」的指引，拼进空转提示里。都做完了就提醒 emit。"""
        for i, it in enumerate(self.edit_checklist):
            if i not in self._edit_done:
                sids = ",".join(it["sids"]) or "—"
                return "下一个未完成项 [%d]：%s(sids=%s) — %s" % (
                    i, it["tool"], sids, it["target"])
        if self.edit_checklist:
            return "checklist 已全部完成，最后一项是 emit——现在就该 emit 落盘。"
        return "尚未规划 checklist（plan_edit），先规划再改。"

    def _call(self, name, args, why, expect_n=None, label=None, alias=None):
        # 步骤标识优先用 agent 给的语义标签（load / pf / win ...）：
        #  - 回放时不受「失败恢复多消耗了几轮」影响，引用永远指向同一个实体
        #  - 证据清单变成可读的一串名字，评委会更容易顺着读下去
        # 标签必须唯一，重名直接拒绝 —— 否则引用会静默指向另一步。
        rename = None
        if label:
            base = label
            k = 2
            while label in self.results and k < 100:
                label = "%s_%d" % (base, k)
                k += 1
            if label != base:
                # 标签唯一是硬约束（否则引用会静默指向另一步），但直接拒绝等于白烧一轮。
                # 改为自动加后缀并明确告知新名字：约束仍成立，代价从「一轮」降到「一句提示」。
                rename = (base, label)
                self.L.append("label_renamed", {"from": base, "to": label, "tool": name})
            sid = label
        else:
            # 步骤号与轮次解耦：重复只读调用会把轮次退还（见 _refund），
            # 若用 turn 当编号，退还后会生成重复的 s12，证据引用会静默指向另一条。
            self._sid_n += 1
            sid = "s%d" % self._sid_n

        # EDIT 空转硬拒：只拒「同一问再问一遍」——同工具、同参数、场景几何也没变。
        #
        # 旧判据是「连续只读了 ≥6 步」，实测**报假**：T10 动手前必须 7+ 步纯读
        # （量三个插脚截面、配三个凹槽）。第 7 步起被连拒 3 次，它拿不到插脚中心，
        # 最后交出一串 null，缺证理由还写「profile/pockets 返回被截断」—— 那句是编的：
        # 那些观察 1.7~2.1 KB，polygon/center 全在里面，预算 4216 根本没触发。
        # 空转的定义是「问不出新东西」，不是「问得多」。键里带几何指纹，所以
        # 「改完再量一遍」永远不算重复（指纹变了，返回确实会变）。
        if (self.phase == "EDIT" and name not in EDIT_TOOLS and name != "emit"
                and self._edit_ro_rejects < self._edit_ro_max):
            read_sig = (name, _canon_args(args), self._scene_fp())
            first = self._edit_reads.get(read_sig)
            if first is not None:
                self._edit_ro_rejects += 1
                left = self._edit_ro_max - self._edit_ro_rejects
                pend = [i for i in range(len(self.edit_checklist))
                        if i not in self._edit_done]
                nxt = ""
                if pend:
                    it = self.edit_checklist[pend[0]]
                    nxt = "清单里下一项还没做：%s(sids=%s)，可以直接做它。" % (
                        it["tool"], ",".join(it["sids"]) or "—")
                elif not self.edits:
                    nxt = "这一阶段还没改过任何几何，先调编辑工具。"
                # 拒绝时把上次的返回原样带上。理由：这次调用确实不该执行（几何没变，
                # 重算结果必然一字不差），但「不执行」不等于「不告诉它答案」——
                # 原先把 obs 只写成一段说明，模型手里没数，往往再换一次参数重查，
                # 等于用两轮拿一次的信息。现在一轮就拿到数，只是提示它别再问了。
                prev = next((s for s in reversed(self.steps)
                             if s.get("id") == first), None)
                prev_obs = (prev or {}).get("obs") or ""
                if len(prev_obs) > 1000:
                    prev_obs = prev_obs[:1000] + " …（后续省略，原文在步骤 %s）" % first
                obs = ("本次 %s 调用没有执行：它和 %s 是同工具、同参数，且几何自那之后没有变化 —— "
                       "重算一遍返回的必然还是下面这份，直接用即可：\n%s\n"
                       "%s"
                       "（第 %d 次重复；再重复 %d 次后按放行处理，但那时结果仍是这一份。）"
                       % (name, first, prev_obs, nxt,
                          self._edit_ro_rejects, left))
                self.steps.append({"id": sid, "phase": self.phase, "tool": name,
                                   "args": _short(args, 200), "why": why,
                                   "rejected": True, "why_rejected": "同参数重复调用",
                                   "obs": obs})
                self.L.append("edit_ro_reject", {"step": sid, "tool": name,
                                                 "dup_of": first,
                                                 "readonly_streak": self._readonly_in_edit,
                                                 "n": self._edit_ro_rejects})
                # 不退轮：拒绝要真的花掉一轮，预算压力才会把它推回编辑/落盘。
                return
            self._edit_reads[read_sig] = sid
        self.bus.notes = []
        try:
            args = self.bus.resolve(args, self.results, self.tool_of)
        except Exception as e:
            self.L.append("resolve_error", {"step": sid, "tool": name, "args": _short(args),
                                            "error": "%s: %s" % (type(e).__name__, e)})
            self.steps.append({"id": sid, "phase": self.phase, "tool": name, "args": _short(args, 300),
                               "why": why, "error": "引用解析失败：%s" % e})
            return
        # 别名纠正（@load → 实际步骤 all、.items → .solids）：已经按意图解析了，
        # 但必须把「正确的写法」说出来，否则它下一次还写错。
        ref_note = ""
        if self.bus.notes:
            parts = []
            for nt in self.bus.notes:
                if "field" in nt:
                    parts.append("%s 的字段名是 %s，不是 %s" % (nt["ref"], nt["to"], nt["field"]))
                else:
                    parts.append("%s 已按最近一次 %s 步骤解析为 @%s，以后请直接写 @%s"
                                 % (nt["ref"], nt.get("tool") or "同名", nt["to"], nt["to"]))
            ref_note = "；".join(parts)
            for nt in self.bus.notes:
                self.L.append("ref_alias", nt)
            self.bus.notes = []

        self.L.append("decision", {"step": sid, "phase": self.phase, "tool": name,
                                   "args": _short(args), "why": why,
                                   "expect_n": expect_n if expect_n is not None else self.expect.get(sid)})

        sig = hashlib.sha256((name + json.dumps(args, sort_keys=True, default=str)).encode()).hexdigest()[:12]
        self._sig_count[sig] = self._sig_count.get(sig, 0) + 1
        repeat = self._sig_count[sig]
        if repeat >= 3:
            # 只读调用的重复不等于「原地打转」：fit_sphere / pick / mesh_health 这些
            # 同一个参数再算一遍，结果一个比特都不会变。实测 agent 会在复核阶段
            # 把同一个 fit_sphere 连调三次，然后整轮被判停滞 —— 它其实只差一次提交。
            # 所以：只读调用第 3 次起直接返回缓存 + 明确提示推进；连重复 9 次才终止。
            # 会改几何的调用不改这个规则 —— 重复编辑是真的危险。
            pure = name not in EDIT_TOOLS and name != "emit"
            cached = self._sig_obs.get(sig)
            if pure and not cached and sig in self._sig_err and repeat < 9:
                # 失败过的调用没有可复用的返回，但「同样的参数再调一次」也只会得到同一个报错。
                # 一次失败就判整轮停滞太狠（实测是参数格式问题，改一下就好），
                # 所以这里把报错原样再摆一次，并指出去改哪里。
                err = self._sig_err[sig]
                obs = json.dumps({"_repeat": "第 %d 次完全相同的调用，上次就失败了：%s。"
                                             "同样的参数不会得到不同结果 —— 改参数（列表要写成真正的数组，"
                                             "或直接用 @步骤.items 引用），或者换一条路。" % (repeat, err[:200])},
                                 ensure_ascii=False)
                step = {"id": sid, "phase": self.phase, "tool": name, "args": _short(args, 300),
                        "why": why, "error": err, "hint": "重复了上次失败的调用", "obs": obs}
                self.steps.append(step)
                self.L.append("stall_warn", {"step": sid, "tool": name, "repeat": repeat,
                                             "action": "same_error"})
                self._refund(sid)
                return
            if pure and cached and repeat < 9:
                obs, stats = cached
                first = self._sig_first.get(sig, "")
                obs = obs[:-1] + (
                    ',"_repeat":"第 %d 次完全相同的只读调用，返回的是缓存结果（没有重算）。'
                    '同样内容已在步骤 %s 返回过，需要它时写 @%s.items 引用即可，不必再传一次参数。'
                    '再重复不会带来新信息：换判据，或者 advance_phase 推进到下一阶段。"}'
                    % (repeat, first or "（无）", first or "step"))
                step = {"id": sid, "phase": self.phase, "tool": name, "args": _short(args, 300),
                        "why": why, "n": stats.get("n"),
                        "expect_n": expect_n if expect_n is not None else self.expect.get(sid),
                        "hint": "重复的只读调用：已返回缓存，请推进阶段",
                        "obs": obs, "repeat": repeat, "rejected": False}
                self.steps.append(step)
                # 缓存命中也要登记。不登记的话，这一步在账本里有一个成功的 step id，
                # 却不在 results 里：之后 @它 引用不到、把它写进 evidence 也会被判「不存在」。
                # 实测 agent 就因为引用了缓存步骤，答案被审计拒掉、然后在原地打转。
                if sig in self._sig_out:
                    self.results[sid] = copy.deepcopy(self._sig_out[sig])
                self.L.append("stall_warn", {"step": sid, "tool": name, "repeat": repeat,
                                             "action": "cached"})
                # 命中缓存 = 这一步什么新东西都没带来，计入打转计数。
                # 实测 T01 第 1 问在旋转副本上连查 6 次同一面墙、每次都被缓存接住、
                # 最后一次直接判 STALLED —— 它其实早已有全部数字，只差收口。
                self._spin += 1
                self._refund(sid)
                self._maybe_force(sid, step, "连续 %d 步没有带回新数字（这一步命中缓存）" % self._spin)
                return
            self.L.append("stall_abort", {"step": sid, "tool": name, "repeat": repeat})
            self._finish("STALLED")
            return

        gen0 = self.bus.gen
        try:
            out = self.bus.call(name, args, sid)
        except Exception as e:
            step = {"id": sid, "phase": self.phase, "tool": name,
                    "args": _short(args, 300), "why": why,
                    "error": str(e)[:300]}
            if ref_note:
                step["hint"] = "引用已自动纠正：" + ref_note
            self.steps.append(step)
            # 工具错误留在本阶段处理：参数写错是可当场修正的机械问题，
            # 不该升级成「证据不足」并把人吸进自救态。实测这一点会让智能体
            # 把 80% 的轮次耗在 RECOVER 里反复试探，再也没回到识别环节。
            self.L.append("tool_error", {"step": sid, "tool": name, "error": str(e)[:300]})
            self._sig_err[sig] = str(e)[:300]
            return

        self.results[sid] = out
        self.tool_of[sid] = name
        if rename:
            out = dict(out) if isinstance(out, dict) else {"value": out}
            out["_label"] = ("标签 %s 已被占用，本次步骤记为 %s；后续引用请用 @%s。"
                             % (rename[0], rename[1], rename[1]))
        if alias:
            # 「取代」而不是「新增」：失败步骤的旧结果留在账本里，但引用解析改用新结果。
            # 没有这一条，回放时 @win.items 会永远指向那次返回 0 条的调用。
            self.results[alias] = out
            self.L.append("label_superseded", {"alias": alias, "by": sid, "tool": name})
        obs, stats = sch.observe(name, out)
        self._sig_obs[sig] = (obs, stats)
        self._sig_out[sig] = out
        self._sig_first.setdefault(sig, sid)

        # 几何被改过 -> 拓扑可能对不上了，主动推一句。
        # 这是「信息」不是「规则」：不拦任何动作，只把「谁掉队了」摆到眼前。
        # 没有这一条，T06 那种「墙改圆了、玻璃还是方片」在那一轮没有任何反馈 ——
        # 模型得自己想起来「我刚才是不是该回头查一次族」，而它通常想不起来。
        if self.bus.gen != gen0:
            note = self._topology_note(_arg_sids(args))
            if note and isinstance(obs, str) and obs.rstrip().endswith("}"):
                obs = (obs.rstrip()[:-1]
                       + ',"_topology":%s}' % json.dumps(note, ensure_ascii=False))

        # 「换措辞问同一个东西」：参数不同、返回一字不差。这类步骤在账本里占
        # 全部只读步的 7%，而现有签名检测一条都抓不到（签名按参数算）。
        # 处理方式是提示而不是拦截：结果照给（它可能确实要看），但明确说「与第 X 步完全相同」，
        # 并计入打转计数 —— 连续几步这样就说明该换阶段了。
        same_as = None
        if name in STRUCT_TOOLS:
            fp = _out_fp(obs)
            if fp:
                same_as = self._out_seen.get(fp)
                if same_as and same_as != sid:
                    self._spin += 1
                    self.L.append("dup_output", {"step": sid, "tool": name, "same_as": same_as})
                elif not same_as:
                    self._out_seen[fp] = sid

        if same_as:
            obs = obs[:-1] + (',"_same_result":"这一步的返回与步骤 %s 完全相同 —— 换措辞不会换结果。'
                              '需要这个结果时写 @%s.字段 引用；要继续就必须换正交判据，'
                              '或者推进阶段。"}' % (same_as, same_as))
        if ref_note:
            obs = obs[:-1] + (',"_ref":"%s"}' % ref_note.replace('"', "'"))
        if repeat >= 2:
            # 第二次调用完全相同的参数时就必须提醒：返回值不会变，第 3 次会被判停滞。
            # 等到第 3 次才报错是不负责任的 —— 那时智能体已经浪费了两轮，而且它并不知道
            # 自己在原地打转（它以为每次都在“补全信息”）。
            obs = obs[:-1] + (',"_repeat":"你已用完全相同的参数调用过 %s，返回结果不会改变。'
                              '同样的调用第 3 次会被判为停滞并终止本次运行。'
                              '要推进就必须换参数、换工具，或前进到下一阶段。"}' % name)
        n = stats.get("n")
        want = expect_n if expect_n is not None else self.expect.get(sid)
        step = {"id": sid, "phase": self.phase, "tool": name, "args": _short(args, 300),
                "why": why, "n": n, "expect_n": want,
                "hint": sch.hint_for(name, stats), "obs": obs}
        if same_as:
            step["hint"] = "返回与步骤 %s 完全相同" % same_as
            step["dup_of"] = same_as
        # 「同一批实体、同一个工具」反复查 —— 这条写了又撤了，记在这里免得再犯：
        # 本来想抓 T10 那种「34 次 select 只换 fields」，判据取「入参里提到的实体集合」。
        # 实测全是误报：agent 每次都把全部 20 个实体当 items 传，实体集合恒等，
        # 而 where 不同 → 返回完全不同。更糟的是提示只能写「返回不会变」，
        # 而它确实会变 —— 编排层说假话比不说更坏，T10 那轮 10 次误报之后很快报缺证。
        # 「换了措辞、返回一字不差」这一类本来就有 dup_output 在抓，不需要重复造。
        # EDIT 里连续只读：edit_loop_warn 抓的是「反复调同一个编辑工具」，这里补另一头。
        # 只提醒、不拦 —— 动手前的侦察是合法动作（T10 需要 7+ 步），拦的活交给上面
        # 「同参数重复」那条硬拒。措辞不能说「几何一次没改」：可能第 3 步改过、
        # 之后连读 6 步，那是「最近 N 步」而不是「全程」。编排层宁可少说也不说假话。
        if self.phase == "EDIT":
            if name in EDIT_TOOLS or name in ("emit", "load"):
                self._readonly_in_edit = 0
            elif name not in ("plan_edit", "advance_phase"):
                self._readonly_in_edit += 1
                if self._readonly_in_edit % 6 == 0:
                    pend = [i for i in range(len(self.edit_checklist))
                            if i not in self._edit_done]
                    nxt = ""
                    if pend:
                        it = self.edit_checklist[pend[0]]
                        nxt = "清单里下一项：%s(sids=%s)。" % (
                            it["tool"], ",".join(it["sids"]) or "—")
                    self.L.append("edit_stall_warn", {"step": sid, "tool": name,
                                                      "count": self._readonly_in_edit})
                    step["hint"] = ("EDIT 里最近 %d 步都是只读" % self._readonly_in_edit)
                    if isinstance(step.get("obs"), str) and step["obs"].rstrip().endswith("}"):
                        step["obs"] = step["obs"].rstrip()[:-1] + (
                            ',"_edit_stall":"你在 EDIT 里最近 %d 步都是只读调用。'
                            '如果侦察够了就动手；要交卷就 emit。%s"}'
                            % (self._readonly_in_edit, nxt))
        self.steps.append(step)
        if same_as:
            self._maybe_force(sid, step, "连续 %d 步返回与已有步骤完全相同" % self._spin)

        if name in ("select", "pick") and n == 1:
            items = out.get("items") or ([out["item"]] if out.get("item") else [])
            # 只登记「实体命中」。pick 也可以拿来取一个洞口矩形、一个数 —— 那不是角色，
            # 没有 sid，硬登记会 KeyError 把整轮打断（实测 T01-1 在 VERIFY 里就这样崩过一次）。
            if items and isinstance(items[0], dict) and "sid" in items[0]:
                # 步骤标签兼作角色名：agent 给这一步起名 door_leaf，就表示「我确认这就是门扇」。
                # 这样决策板上的内容来自 agent 自己的声明，而不是编排层替它猜。
                self.roles[sid] = items[0]["sid"]
                self.L.append("role_decided", {"role": sid, "sid": items[0]["sid"],
                                               "evidence": _short(args, 200)})
                # 「唯一命中」只是必要条件。这里顺手记一条：这次唯一的命中，
                # 有几条判据能指出具体反例（哪个候选满足其余条件、偏偏不满足这一条）。
                # 纯计算、不占轮次；报告里会显示成 8/12 这样的数字，判据密度一眼可见。
                if name == "select":
                    try:
                        from tools.ops import witness_check
                        ev = witness_check(args.get("items"), args.get("where") or {},
                                           items[0]["sid"])
                    except Exception:
                        ev = None
                    if ev:
                        self.role_evidence.append({"role": sid, **ev})
                        self.L.append("role_witness", {"role": sid, **ev})
                        if ev["n_witnessed"] < ev["n_cond"]:
                            step["hint"] = ("这次唯一命中里有 %d/%d 条判据指不出反例 —— "
                                            "它们不构成独立证据；要更稳就用 select(probe=true) 看明细"
                                            % (ev["n_cond"] - ev["n_witnessed"], ev["n_cond"]))
        # 轮次的两个大头都在这里：
        #  ① select 换条件反复试 —— 命中集合根本没变，说明判据没换，只是措辞换了；
        #  ② 重复 load —— load 会清空去重计数，所以"再读一遍"永远不会被判成重复调用。
        if name == "select" and isinstance(out, dict):
            hit = frozenset(i.get("sid") for i in (out.get("items") or [])
                            if isinstance(i, dict))
            if self._last_select is not None and hit == self._last_select:
                self._spin += 1
                msg = ("命中集合与上一步完全相同（%d 个），换条件没带来新信息 —— "
                       "要么换一条正交判据，要么推进阶段。" % len(hit))
                if isinstance(obs, str) and obs.rstrip().endswith("}"):
                    step["obs"] = obs.rstrip()[:-1] + ',"_same_hits":%s}' % json.dumps(
                        msg, ensure_ascii=False)
                step["hint"] = "命中集合没变（%d 个）" % len(hit)
                self._maybe_force(sid, step, "select 命中集合连续不变")
            else:
                self._spin = 0
            self._last_select = hit
            if len(hit) == 1:
                step["hint"] = ("已唯一命中 %s —— 别再筛同类条件，接着量或直接推进"
                                % next(iter(hit)))
        # 方案 2：select 回传旧指纹的提醒。
        # 实测 T06：agent 把上一轮 select 输出原样回传，几何期间已被 stretch_axis 改过。
        # select 里 d.update(it) 会用旧字段覆盖场景重算 → select 说 C004 右边界 9.4、
        # mesh_health 说 12.1，agent 判「状态矛盾」反复横跳直至放弃（一整轮废掉）。
        # 这里不比 select 输出的 bbox 与场景当前真实 bbox，不一致就提醒它「这是旧指纹」。
        # 只提醒不拦：可能是参照系坐标（principal_frame 的 items_frame），那是合法用法。
        if name == "select" and isinstance(out, dict):
            try:
                cur = {s.sid: s.bbox() for s in self.bus.scene}
                stale = []
                for it in (out.get("items") or []):
                    if not isinstance(it, dict) or "sid" not in it:
                        continue
                    sid = it["sid"]
                    if sid not in cur:
                        continue
                    lo = it.get("bbox_lo")
                    hi = it.get("bbox_hi")
                    if lo is None or hi is None:
                        continue
                    clo, chi = cur[sid]
                    # 任一轴偏差 >5mm 且 bbox 跨度不同 → 判定旧指纹
                    dlo = max(abs(lo[j] - clo[j]) for j in range(3))
                    dhi = max(abs(hi[j] - chi[j]) for j in range(3))
                    if max(dlo, dhi) > 0.005:
                        stale.append((sid, [round(x, 2) for x in lo], [round(x, 2) for x in hi]))
                if stale:
                    desc = "；".join("%s bbox %s~%s" % (s, a, b) for s, a, b in stale[:3])
                    msg = ("你回传的 select 输入里带了旧几何字段，输出与场景当前不符：%s。"
                           "这多半是上一轮 select 的输出被原样回传、而几何已被 edit 工具改过。"
                           "正确做法：传纯 sid（如 [\"%s\"]），不要回传带 bbox/dims 的旧 dict —— "
                           "场景重算会给出当前真实包围盒。" % (desc, stale[0][0]))
                    if isinstance(obs, str) and obs.rstrip().endswith("}"):
                        step["obs"] = obs.rstrip()[:-1] + ',"_stale_fp":%s}' % json.dumps(
                            msg, ensure_ascii=False)
                    step["hint"] = "select 回传旧指纹（%d 个实体 bbox 与场景不符），改用纯 sid 重查" % len(stale)
                    self.L.append("stale_fingerprint",
                                  {"step": sid, "stale": [s for s, _, _ in stale]})
            except Exception:
                pass
        if name == "load" and isinstance(out, dict):
            p_ = (out.get("meta") or {}).get("path")
            n_seen = self._loaded.get(p_, 0)
            if n_seen >= 1:
                # 同一路径重复读：不重算、不清去重计数，直接把"没变化"讲明白
                msg = ("这个文件已经读过 %d 次，场景没有变化 —— 不要重复 load；"
                       "要继续就用已返回的 sid（@第一步.solids）。" % (n_seen + 1))
                if isinstance(obs, str) and obs.rstrip().endswith("}"):
                    step["obs"] = obs.rstrip()[:-1] + ',"_reload":%s}' % json.dumps(
                        msg, ensure_ascii=False)
                step["hint"] = "重复读入同一文件"
                self._spin += 1
            else:
                self._loaded[p_] = 0
            self._loaded[p_] = n_seen + 1

        if name in ("distance", "rank", "section", "mesh_health",
                    "footprint", "clearance", "opening_edge",
                    # 运动层与形状层的产物同样是「可复核的量」：扫掠角度、接触/重叠判定、
                    # 截面轮廓、凹坑、配准结果。不登记的话，靠碰撞判定收尾的任务
                    # 会卡在 MEASURE 阶段推不动 —— 它测的都是「会不会撞」，不是「多远」。
                    "collide", "sweep_rotate", "sweep_translate",
                    "profile", "pockets", "regid2d",
                    # angle / openings 也是「产出一个可复核的量」：一个夹角、一组洞口矩形。
                    # 漏登记的直接后果是 MEASURE 门控永远判「还没量过」，模型交不了卷。
                    "angle", "openings", "assembly",
                    # 球拟合 / 球-区域关系 / 接触面积 / 投影面积 / 二分求高度：同样是
                    # 「产出一个可复核的量」。漏登记实测于 T02：fit_sphere 明明返回了
                    # radius=1.0、sphere_region 返回 signed_gap=0.25 / inside_volume=4.19，
                    # 但 draft board 只列 assembly 的宽高，模型据此在 unknowns 里写
                    # 「fit_sphere 与 sphere_region 多次调用均未返回数值」，交出全 null
                    # 答案还被判 OK —— 因为第五道审计也是看 _has_numbers()，而它只认
                    # measurements，于是「有数没整理」这条根本没被触发。
                    # calc 不在此列：它是纯算术，登记了会被用来反复刷「新数字」，
                    # 把空转检测（_spin）冲掉。
                    "fit_sphere", "sphere_region", "contact_area",
                    "proj_area", "solve_section_height"):
            # 凡是「产出一个可复核的量」的工具都算测量。早先只认 distance/rank/section，
            # 于是编排型任务（占地、距门、体检）全都不算数，MEASURE 阶段永远推不动。
            self.measurements.append(sid)
            self._note_fresh_numbers(sid, out)
            # 预算纪律：这一量到底带回了新数字吗？没有就往打转计数上记一笔。
            # 判据取「有没有新数字」而不是「量了几步」—— 步数阈值会误伤真有活干的题
            # （四小问合并的长题要量十几步），而「连续 5 步一个新数都没有」在任何题上
            # 都只意味着一件事：现在的判据问不出新东西了，该换个阶段做事。
            if self._meas_fresh and self._meas_fresh[-1][1] == 0:
                self._spin += 1
            else:
                self._spin = 0
            if len(self.measurements) >= 5:
                self._maybe_force(sid, step, "测量已连续 %d 步没有带回新数字" % self._spin)
        # 查出洞口之后，下一步该做的是「定族」，而不是接着用 select 试尺寸。
        # 这一句只是流程提示（不含任何语义判断）：族给出的是接触证据，不是标签。
        if name == "openings" and isinstance(out, dict) and out.get("openings"):
            if isinstance(obs, str) and obs.rstrip().endswith("}"):
                step["obs"] = obs.rstrip()[:-1] + (
                    ',"_next":"洞口已经找到。下一步用 assembly(walls=[这面墙]) 一次性把'
                    '「谁挂在洞口上」定下来 —— 它会给出每族的 grounded / 下框 / 扇 / 语义范围，'
                    '比逐个 select 试形状省得多。族定完之后再判语义，不要再筛尺寸。"}')

        # 语义范围收窄：assembly 已经把「谁挂在哪个洞口上」算清楚了，就不再让它翻全场景。
        # 这里只收窄**范围**（可能的词），不替它选词 —— 选词仍是模型的事，理由是几何 facts。
        if name == "assembly" and isinstance(out, dict) and out.get("families"):
            scopes = []
            for i, f in enumerate(out["families"], 1):
                ft = f.get("facts") or {}
                g, rail, sash = ft.get("grounded"), ft.get("has_bottom_rail"), ft.get("has_sash")
                if g is None:
                    opts = [SCOPE_LABELS[0], SCOPE_LABELS[1], SCOPE_LABELS[3]]
                elif not g:
                    opts = [SCOPE_LABELS[1], SCOPE_LABELS[3]]
                elif rail:
                    opts = [SCOPE_LABELS[2], SCOPE_LABELS[3]]
                elif sash:
                    opts = [SCOPE_LABELS[0], SCOPE_LABELS[3]]
                else:
                    opts = [SCOPE_LABELS[0], SCOPE_LABELS[2], SCOPE_LABELS[3]]
                scopes.append({"family": "F%d" % i, "wall": f.get("wall"),
                               "opening": [f["opening"]["width"], f["opening"]["height"]],
                               "facts": {"grounded": g, "rail": rail, "sash": sash,
                                         "sash_angle_deg": ft.get("sash_angle_deg")},
                               "label_scope": opts})
            loose = out.get("loose") or []
            note = ("族已定：%s。语义范围按 SYSTEM 第 4c 条收窄 —— 每个族只能从 label_scope 里选一个词，"
                    "选定后直接把答案写出来，不要再用尺寸/面积筛一遍。"
                    "未列入任何族的 %d 件构件是非门窗，不要给它们贴门窗标签。"
                    % ("；".join("%s 墙%s→%s" % (x["family"], x["wall"], "/".join(x["label_scope"]))
                                 for x in scopes), len(loose)))
            if isinstance(obs, str) and obs.rstrip().endswith("}"):
                step["obs"] = obs.rstrip()[:-1] + ',"_scope":%s,' \
                              '"_scope_note":%s}' % (json.dumps(scopes, ensure_ascii=False),
                                                     json.dumps(note, ensure_ascii=False))
            step["hint"] = "语义范围已收窄到 %d 个族" % len(scopes)
            for x in scopes:
                self.families[x["family"]] = {"wall": x["wall"], "facts": x["facts"],
                                              "label_scope": x["label_scope"]}
            self.assembly_steps.append(sid)
            self.L.append("scope_narrowed", {"step": sid, "n_families": len(scopes),
                                             "scopes": scopes})

        if name in EDIT_TOOLS:
            self.edits.append({"step": sid, "tool": name, "args": _short(args, 200)})
            self.L.append("geometry_edited", {"step": sid, "tool": name, "phase": self.phase})
            # 几何变了，「相同参数 = 相同结果」这个前提就不成立了。
            # 不清空的话，编辑前量一次、编辑后再量一次会被判成「原地打转」，
            # 而它恰恰是本层最该做的动作：改前改后各量一遍。
            self._sig_count.clear()
            self._out_seen.clear()
            # 「这个数以前出现过」的前提同样失效：改完之后 3.2 m 还是 3.2 m，但指的是新的东西。
            self._seen_nums.clear()
            self._meas_fresh.clear()
            # EDIT 内的空转检测 + checklist 打勾。
            # 空转定义：同一 (tool, sids) 签名在 EDIT 里出现 ≥2 次。左挪 1mm 再右挪 1mm
            # 对最终成果没影响，但反复做就是死循环——编排层打断并提示回 checklist。
            # checklist 打勾：编辑动作匹配到某一项（tool 相同 + sids 有交集）就标记完成。
            if self.phase == "EDIT":
                sids_now = set(_result_sids(out) if isinstance(out, dict) else [])
                # 从（已解析的）args 里再兜底取 sids：不是每个工具的返回都带 sid 列表
                # （translate 返回 {moved:[...]}、to_cylinder 只回一个 sid）。
                sids_now |= _arg_sids(args)
                sig = (name, frozenset(sids_now))
                self._edit_sigs[sig] = self._edit_sigs.get(sig, 0) + 1
                # checklist 打勾（只勾第一项匹配的未完成项）
                matched = -1
                for i, it in enumerate(self.edit_checklist):
                    if i in self._edit_done:
                        continue
                    if it["tool"] == name and (set(it["sids"]) & sids_now
                                               or not it["sids"] or not sids_now):
                        self._edit_done.add(i)
                        matched = i
                        break
                if matched >= 0:
                    self.L.append("checklist_done", {"index": matched,
                                                     "tool": name, "step": sid})
                # 空转提示：同一签名 ≥2 次，说明它在反复做同一处改动。
                # reset / duplicate 不进这条：它们不带 sids，签名恒为同一个，文案「你已经在
                # reset(sids=?) 上改了 2 次，左挪 1mm 右挪 1mm」既不对题也没用
                # （reset 的代价由前面那道理性检查说，不靠次数提醒）。
                if self._edit_sigs[sig] >= 2 and name not in ("reset", "duplicate"):
                    nxt = self._next_checklist_hint()
                    msg = ("你已经在 %s(sids=%s) 上改了 %d 次——这就是「左挪 1mm 右挪 1mm」的空转，"
                           "对最终成果没有影响。回到 checklist 的下一个未完成项，"
                           "或者如果都做完了就 emit 落盘。%s"
                           % (name, ",".join(sorted(sids_now)) or "?",
                              self._edit_sigs[sig], nxt))
                    if isinstance(obs, str) and obs.rstrip().endswith("}"):
                        step["obs"] = obs.rstrip()[:-1] + ',"_edit_loop":%s}' % json.dumps(
                            msg, ensure_ascii=False)
                    step["hint"] = "同一处改动重复 %d 次，判空转" % self._edit_sigs[sig]
                    self.L.append("edit_loop_warn", {"step": sid, "tool": name,
                                                     "sids": sorted(sids_now),
                                                     "count": self._edit_sigs[sig]})
        if name == "emit" and isinstance(out, dict) and out.get("path"):
            self.emitted.add(out["path"])
            self._emitted_artifacts[out["path"]] = (out["order"], out["full_scene"])
            # 先给 emit 自己那一项打勾，再算「还差几项」。
            # emit 不在 EDIT_TOOLS 里，所以不会走上面那套 (tool, sids) 打勾；不打这一步，
            # 「还差 1/3 项：emit(sids=—)」会在落盘成功后立刻出现 —— 实测 T08#1 就是这样：
            # 落盘成功、清单说 emit 还没做 → agent 以为没写对，又 emit 一次，两轮空转，
            # 最后在 EDIT 里耗尽轮次交了 INSUFFICIENT_EVIDENCE（椅子位移量其实早算对了）。
            # 多产物清单（T05「三个位置各一份」）有多个 emit 项，一次 emit 勾掉第一个未勾的即可。
            for _i, _it in enumerate(self.edit_checklist):
                if _i in self._edit_done:
                    continue
                if _it.get("tool") == "emit":
                    self._edit_done.add(_i)
                    self.L.append("checklist_done", {"index": _i, "tool": "emit",
                                                     "step": sid})
                    break
            # 记下这一版长什么样：下次 emit 若签名完全相同，就是「同一份东西再写一遍」。
            self._emit_last_sig = self._emit_cur_sig
            # 记下本次落盘时完成了多少项：下次 emit 用它判断「中间产物」还是「空转再落一次」
            self._done_at_emit = len(self._edit_done)
            # emit 是 checklist 的最后一项，但 agent 常做完一部分就落盘（实测 T06 做完 8/13
            # 项就 emit，跳过 5.4 那一步 → 答案 net_width_54_m=null）。软提示，不硬拦：
            # 清单里有的项可能确实做不了，硬拦会变成死锁；但要让 agent 自己看到"还差哪几项"。
            if self.edit_checklist and len(self._edit_done) < len(self.edit_checklist):
                pending = [i for i in range(len(self.edit_checklist))
                           if i not in self._edit_done]
                pend_desc = "、".join("%s(sids=%s)" % (self.edit_checklist[i]["tool"],
                                                     ",".join(self.edit_checklist[i]["sids"]) or "—")
                                      for i in pending[:4])
                msg = ("已落盘，但执行清单还差 %d/%d 项没做：%s。"
                       "如果这些项确实做不了，就在最终答案里写进 unknowns 说明原因；"
                       "能做的话先把它们做完再重新 emit。"
                       % (len(pending), len(self.edit_checklist), pend_desc))
                step["hint"] = ("清单还差 %d 项（%s）" % (len(pending), pend_desc))
                if isinstance(obs, str) and obs.rstrip().endswith("}"):
                    step["obs"] = obs.rstrip()[:-1] + ',"_pending":%s}' % json.dumps(
                        msg, ensure_ascii=False)
                self.L.append("checklist_pending_at_emit",
                              {"done": len(self._edit_done), "total": len(self.edit_checklist),
                               "pending": pending})
        if name == "load" and isinstance(out, dict):
            # load 会把整个场景换掉，「同参数 = 同结果」这个前提随之失效：
            # 同一句 sweep_rotate 在状态1 和状态2 上本来就该给出不同角度。
            self._sig_count.clear()
            self._out_seen.clear()
            self._seen_nums.clear()
            self._meas_fresh.clear()
            p = (out.get("meta") or {}).get("path")
            if p in self.emitted:
                # 只有「读回的正是自己刚写出去的那个文件」才算复核。
                # 重读原始模型不算 —— 那是在看没改过的东西。
                self.reloaded.add(p)
                self.L.append("reloaded_own_output", {"step": sid, "path": p})

        # 「失败被消解」不该只在 RECOVER 里成立。
        # 实测 T01 第 1 问：模型在 VERIFY 里自己换了组参数把墙数补对（3 面），
        # 但那条 count_mismatch 仍挂着未消解 → advance_phase 被门控拒 → 被迫进 RECOVER
        # 再绕一圈 → 70 轮耗尽。同一个工具、同一个期望数，补对了就是补对了，
        # 与它当时站在哪个阶段无关。
        cur_sids = _result_sids(out)
        for f in self.failures:
            if f.get("resolved"):
                continue
            how = _resolve_reason(f, name, want, n, cur_sids, self.phase)
            if how:
                f["resolved"] = True
                f["resolved_by"] = sid
                f["how"] = how
                self.L.append("failure_resolved", {"step": f["step"], "by": sid,
                                                   "tool": name, "phase": self.phase,
                                                   "how": how})

        if want is None or n == want:
            self._tick_recover()

        if want is not None and n != want:
            self.failures.append({"step": sid, "kind": "count_mismatch", "tool": name,
                                  "want": want, "got": n,
                                  # 记下当时找到了哪几件：后来者要「包含这些」才算补齐，
                                  # 只比条数会被一次无关的 n=3 骗过去。
                                  "sids": sorted(cur_sids),
                                  "args": _short(args, 300), "resolved": False})
            self._enter_recover(sid, "count_mismatch",
                                "期望 %s 个候选，实得 %s。参数：%s" % (want, n, _short(args, 200)))

        if name == "answer":
            self._audit(sid, out)

    # ------------------------------------------------------------ 阶段推进

    def _topology_note(self, changed=None):
        """几何刚被改过：用族的前后差异写一句「谁跟不上了」。

        `changed` 是这一步被改的 sid 集合，用来挑视角：改了 C006 就只看「洞口在 C006 /
        成员里有 C006」的那些族，不去重算无关的墙 —— 否则每次编辑都要把所有查过的族
        重算一遍，既慢又容易冒出与本次改动无关的噪声。

        只在模型**之前查过族**时才有内容。没查过就不推 —— 推了等于替它判断「哪里该看」，
        而那是它自己的活；编排层只负责把已经发生的事实摆到眼前。
        """
        try:
            from tools.family import _families          # 惰性：避免 import 期循环
            diff = self.bus.topology.after_change(_families, changed)
        except Exception:
            # 推送失败绝不能让一次编辑作废：这里吞掉异常，只当「没什么要说的」。
            return None
        if not diff:
            return None
        return _topology_text(diff)

    def _note_fresh_numbers(self, sid, out):
        """记下这一步带回了几「个从未出现过的数」。

        签名去重只能抓「参数一模一样」的打转。真实的长尾是另一种：换标签、换筛选阈值、
        换一个 pick 目标，参数每次都不一样，返回的数字一字不差 —— 签名比对对它是瞎的。
        这里换一个与签名无关的判据：**这一步有没有让已知量的集合变大**。
        连续几步都不变大，就说明「再量也量不出新东西」，这跟量了几步无关。
        """
        nums = []
        self._flatten_numbers(out, nums)
        q = {round(x, 6) for x in nums}
        fresh = q - self._seen_nums
        self._seen_nums |= q
        self._meas_fresh.append((sid, len(fresh)))
        # 结果必须保留：每一步的结论提炼成结构化 JSON 记忆，随每一轮进 LLM 上下文。
        # 观察可以压成一行表格，但**结论不能压** —— 压掉语义结论就是矛盾的根源。
        self._memo_result(sid, out)
        # 语义事实固化：从 openings / assembly / select(dims) 等工具的返回里提取
        # 参照物身份判据（落地=门/有窗台=窗、厚=框/薄=玻璃），按 sid 持久化。
        # agent 自己算出的结论，这里只做**搬移**：不改语义、不替它选词，只是让这个
        # 结论不会随着原始观察滑出「最近 4 步」窗口而丢失。
        self._extract_facts(sid, out)

    def _memo_result(self, sid, out):
        """提炼这一步的结构化结果，存入 results_memo（每轮随 ctx 传给 LLM）。

        过程可以压缩（obs 压成表格），但**结果必须保留**。原始 obs 里塞了太多噪声
        （ntri、share、edge_pairs 等），LLM 用不上；这里只留「这一步到底产出了什么结论」
        的核心键值对，供下一轮直接引用。与 _draft_board 的区别：_draft_board 只服务
        VERIFY/REPORT 阶段且只认测量步骤；memo 每步都记、每轮都进上下文。

        只记**可复核的结论键**，不记过程量（ntri/idx/unit 等噪声）。避免把整份 obs
        原样塞进记忆——那等于没压缩，上下文会爆。
        """
        if not isinstance(out, dict):
            return
        KEEP = {
            # 洞口：谁落地=门、谁有窗台=窗；shape/rect_fill 决定「这个洞是不是矩形」，
            # net_area 是实际缺料面积（area 只是外接矩形，圆洞会大 26%）
            "openings": ("grounded", "sill_z", "width", "height", "area",
                         "shape", "rect_fill", "net_area"),
            # 族：哪面墙、什么性质
            "assembly": ("wall", "facts", "opening", "label_scope"),
            # 距离/夹角/间隙：核心测量值
            "distance": ("value", "a", "b", "witness_a", "witness_b"),
            "angle": ("angle_deg", "acute_deg", "n_a", "n_b", "a", "b", "dot"),
            "clearance": ("value", "p1", "p2"),
            "collide": ("a", "b", "deepest"),
            "opening_edge": ("edge", "wall", "opening"),
            "select": ("items",),
            "pick": ("item", "items"),
            "footprint": ("rect", "center", "dims"),
            "section": ("area", "height"),
            "mesh_health": ("closed", "boundary_loops", "duplicate_faces"),
            "parts": ("parts", "removed"),
            "principal_frame": ("axes", "origin"),
        }
        keys = KEEP.get(sid.split("_")[0] if "_" in sid else sid)
        # 工具名从 step 里拿（更可靠），但这里用 sid 前缀兜底。实际 tool 名通过调用方传入更准。
        memo = {"sid": sid, "result": {}}
        for k in keys or ():
            if k in out:
                v = out[k]
                # 只留 JSON 可序列化的精简形式
                if isinstance(v, dict):
                    memo["result"][k] = {kk: vv for kk, vv in v.items()
                                         if kk in ("grounded", "sill_z", "width", "height",
                                                   "wall", "family", "opening", "facts",
                                                   "label_scope") and isinstance(vv, (bool, int, float, str, list, dict))}
                elif isinstance(v, list):
                    memo["result"][k] = v[:6]
                elif isinstance(v, (bool, int, float, str)):
                    memo["result"][k] = v
        # 只要还有非空结果就记（避免塞一堆空 memo）
        if memo["result"]:
            # 同一步可能被多次调用（重复），只保留最新
            for i, m in enumerate(self.results_memo):
                if m["sid"] == sid:
                    self.results_memo[i] = memo
                    return
            self.results_memo.append(memo)

    def _extract_facts(self, sid, out):
        """从工具返回里提取「参照物身份」语义事实，按 sid 固化到 self.facts。

        这是解决「自己跟自己矛盾」的根源：agent 在第 5 步推出了「门墙是 C005」，
        到第 12 步算夹角时这个结论丢了（openings 的完整观察滑出了最近 4 步窗口）。
        这里把**结论**（不是原始观察）持久化，每轮都进上下文。

        只做搬移 + 标准化，不替 agent 选词：
          - openings: 落地(grounded=True)→门洞、有窗台(grounded=False)→窗洞
          - assembly: 族里每面墙的 grounded 与 opening 属性
          - select:   fill（体积/包围盒体积）< 0.5 → 空心框/结构；≈1 → 实心玻璃/画心薄片
                      这是拓扑本质判据（框中空、透光件实心），不是厚度这种弱代理。
        纯几何判据，不依赖名称/类别。与 roomtruth 是两套实现（这里只从 agent
        实际调用的工具返回里搬移，不做独立重算）。
        """
        if not isinstance(out, dict):
            return
        tool = sid.split("_")[0] if "_" in sid else sid
        try:
            if tool == "openings":
                for o in (out.get("openings") or []):
                    if not isinstance(o, dict) or "center" not in o:
                        continue
                    # openings 不带 sid，无法按实体归类 —— 用洞口中心近似锚定。
                    # 真正要的是「这面墙是门墙还是窗墙」，需要知道洞口属于哪面墙，
                    # 所以这里只记通用事实：这个洞口是门(落地)还是窗(有窗台)。
                    key = "opening@%.2f_%.2f" % (o.get("center", [0, 0])[0],
                                                 o.get("center", [0, 0])[1])
                    self.facts[key] = {
                        "grounded": o.get("grounded"),
                        "sill_z": o.get("sill_z"),
                        "width": o.get("width"),
                        "height": o.get("height"),
                    }
            elif tool == "assembly":
                for f in (out.get("families") or []):
                    if not isinstance(f, dict):
                        continue
                    wall = f.get("wall")
                    if wall:
                        ft = f.get("facts") or {}
                        self.facts[wall] = {
                            "grounded": ft.get("grounded"),
                            "sill_z": (f.get("opening") or {}).get("sill_z"),
                            "opening_w": (f.get("opening") or {}).get("width"),
                            "opening_h": (f.get("opening") or {}).get("height"),
                            "label_scope": f.get("label_scope"),
                            "_src": "assembly",
                        }
            elif tool == "select":
                for it in (out.get("items") or []):
                    if not isinstance(it, dict) or "sid" not in it:
                        continue
                    # —— 拓扑本质判据（不是厚度）：框是**中空**的（体积只占包围盒一小部分），
                    # 玻璃/画心是**实心**薄片（体积填满包围盒）。fill = 体积/包围盒体积。
                    # 实测 C013 窗框 fill=0.164、C015 画框 fill=0.287（空心）；
                    # C014 玻璃 fill=1.0、C016 画心 fill=1.0（实心）—— 区分力 100%。
                    # 之前用「厚度 >0.05m=框」是弱代理：画框 0.08 vs 画心 0.025 只差 3 倍，
                    # 且画框厚度 0.08 与门扇 0.04 同量级，容易混。fill 是「面与角」的本质：
                    # 框是带内环的环状面，透光件是无内环的实心面。
                    fill = it.get("fill")
                    dims = it.get("dims")
                    rec = {"_src": "select"}
                    if isinstance(fill, (int, float)):
                        rec["fill"] = round(float(fill), 4)
                        # 空心（fill<0.5）= 环状框/结构；实心（fill≈1）= 玻璃/画心薄片。
                        rec["kind"] = ("hollow_frame_or_struct" if fill < 0.5
                                       else "solid_plate")
                    if isinstance(dims, (list, tuple)) and len(dims) >= 3:
                        rec["thinnest_m"] = round(float(min(dims)), 4)
                    if len(rec) > 1:
                        self.facts[it["sid"]] = rec
        except Exception:
            # facts 提取失败不影响主流程 —— 它只是辅助记忆，不是审计依据。
            pass


    def _refund(self, sid):
        """重复的只读调用不消耗轮次预算。

        理由：一次「同样的参数、同样的返回」没有产生任何信息，把它记进轮次等于
        用预算惩罚一个无效动作 —— 实测 T02 在 VERIFY 里这样耗掉 30/41 轮，
        而它真正需要的动作只有「交卷」。
        退还是**有上限**的（默认 6 次）：无限退还会把「原地打转」变成「永远不结束」，
        而且每次仍要花一次 LLM 调用和真实时间。上限用完后按普通轮次计费，
        后续由停滞判定收尾。
        """
        if self._free >= 6:
            return False
        self._free += 1
        self.turn -= 1
        self.L.append("turn_refunded", {"step": sid, "n": self._free})
        return True

    def _maybe_force(self, sid, step, why):
        """连续 5 步「没有带回新东西」→ 编排层代它推进阶段，并把这件事写在明处。

        这是预算纪律，不是替它思考：推进只改「站在哪个阶段」，不改答案、不改证据。
        敢这么做的前提很硬：模型手上已经有它自己要的全部数字（这正是「没有新数字」的含义），
        继续留在本阶段的唯一效果是把轮次烧完 —— 那时结局是 STALLED，什么也交不出来。
        每个阶段只代推一次；代推后还停不住，就交给停滞判定，不无限重来。
        """
        if self._spin < 5:
            return False
        if self.phase in self._forced_from or self.phase not in ("IDENTIFY", "MEASURE", "VERIFY"):
            return False
        # 点位没量齐时不给代推：一旦推出去，MEASURE 就再也回不来了（后续阶段的白名单
        # 语义已经变了），等于把「补量」的窗口永久关掉。代价是这一段可能多烧几轮，
        # 但有界 —— 收口窗口（_maybe_close）到 85% 仍会把它推走，不会无界。
        if self.phase == "MEASURE" and self._points_short():
            if not getattr(self, "_force_held_logged", False):
                self._force_held_logged = True
                self.L.append("force_held", {"step": sid, "phase": self.phase,
                                             "why": "点位未量齐，先不代推",
                                             "points": self._points_short()})
            return False
        if not self._gate_pass():
            # 门控没过（例如还有未消解的失败）说明这不是打转，是在补前置条件。
            self._spin = 0
            self.L.append("force_rejected", {"step": sid, "phase": self.phase,
                                             "why": "门控未过，代为推进不成立"})
            return False
        before = self.phase
        self._advance("连续 5 步没有带回新数字（%s），编排层代为推进" % why)
        if self.phase == before:
            return False
        self._forced_from.add(before)
        self.forced += 1
        self._spin = 0
        note = ("你已连续 5 步没有量到任何新数字（参数在换、结果不变），"
                "编排层按预算纪律把阶段从 %s 推到 %s。这不是新的证据，只是节奏裁决："
                "需要前面那些数时用 @步骤名 引用，不要再取一遍。"
                "现在做与当前阶段相符的事 —— 若已能作答，直接 answer 交卷。" % (before, self.phase))
        obs = step.get("obs")
        if isinstance(obs, str) and obs.rstrip().endswith("}"):
            step["obs"] = obs.rstrip()[:-1] + ',"_phase_forced":%s}' % json.dumps(note, ensure_ascii=False)
        step["hint"] = "已代为推进阶段：%s → %s" % (before, self.phase)
        self.L.append("phase_forced", {"step": sid, "from": before, "to": self.phase, "why": why})
        return True

    def _gate_pass(self):
        """当前阶段的推进门控是否成立（无副作用版，供 _advance 与代为推进共用）。"""
        # EDIT 是必经阶段。纯测量任务（read_only）在这一阶段由编排层自动 pass 占位，
        # 占位字段（edit_skipped=read_only）进账本可审计 —— 不再整段跳过写层。
        if self.phase == "EDIT" and self.read_only and not self._edit_pass_written:
            self._edit_pass_written = True
            sid = "edit_pass"
            self.steps.append({
                "id": sid, "phase": "EDIT", "tool": "pass",
                "why": "纯测量任务：题目没有改动几何的要求",
                "obs": json.dumps({"edit_skipped": "read_only",
                                   "note": "纯测量任务，EDIT 阶段自动 pass 占位。"
                                           "字段保留以供审计：确认「这题该不该编辑」在账本里是显式的。"},
                                  ensure_ascii=False),
            })
            self.L.append("edit_pass", {"step": sid, "why": "read_only"})
        gate = {
            "SURVEY": lambda: {s["tool"] for s in self.steps} >= {"load"},
            # 门槛是「有一条可复核的识别结果」，不是「至少两个」：只点名一个角色的题目
            # （「这个模型里的球多大」）永远凑不到两个，>=2 会把这类题锁死在 IDENTIFY。
            # 多角色任务漏识别不会被这条放过 —— 漏了就在测量时量错，审计会拦住。
            "IDENTIFY": lambda: (self.context()["board"]["n_unique_selections"] >= 1
                                 or self.context()["board"]["n_whole_set"] >= 1),
            # 门槛必须是「在 MEASURE 这一阶段量过」，不能是「账本里有测量」——
            # measurements 是全程累加的，进 MEASURE 时它早就有 IDENTIFY 留下的记录了，
            # 于是门控一进去就成立。实测 T03 两轮：MEASURE 阶段 0 步，直接 advance 到 EDIT，
            # 之后在 VERIFY/REPORT 之间来回弹 5 次，交了 12 个 null。
            "MEASURE": lambda: self._measured_in_measure() >= 1,
            # EDIT_PLAN 的推进门控：写层任务必须先 plan_edit 出非空 checklist（最后一项 emit）；
            # 纯测量任务跳过规划，门控恒过（进 EDIT 后由上面的 read_only pass 占位）。
            "EDIT_PLAN": lambda: self.read_only or bool(self.edit_checklist),
            # 写层的第一条纪律：改了几何就必须落盘。
            # 「改完只在内存里体检一下就交卷」是这类任务最容易出的事 —— 报告很漂亮，
            # 但没有任何可交付的模型。纯测量任务（read_only）由上面的自动 pass 放行。
            "EDIT": lambda: (self.read_only and self._edit_pass_written) or bool(self.emitted),
            # 第二条纪律：落盘之后必须读回。这条是整个写层的地基 ——
            # 没有它，agent 可以在内存里改完、自报体检通过，而磁盘上什么都没变。
            # 纯测量任务没有 emit，DIFF 自动 pass，REVALIDATE 同样放行（无落盘可读回）。
            "REVALIDATE": lambda: (self.read_only
                                   or (bool(self.emitted) and bool(self.reloaded & self.emitted))),
            # DIFF 是编排层自动算的确定性阶段：进 DIFF 时 _enter_diff 已把 diff 报告
            # 算好注入账本，agent 只需读报告再 advance，门控恒过。
            "DIFF": lambda: self._diff_done,
            # VERIFY 拿 DIFF 的结论对照任务卡校验：写层看 edit 结果是否符合要求，
            # 读层看测量值自洽。门槛：没有未消解的失败 + 至少完成一次复核动作
            # （measurements 非空或已 emit），避免空过直接进 REPORT。
            "VERIFY": lambda: (not any(f for f in self.failures if not f.get("resolved"))
                               and (len(self.measurements) >= 1 or bool(self.emitted)
                                    or self.read_only)),
        }.get(self.phase)
        return True if gate is None else bool(gate())

    def _measured_in_measure(self):
        """MEASURE 阶段真正执行成功的测量步数（不看 IDENTIFY/VERIFY 留下的记录）。"""
        n = 0
        for sid in self.measurements:
            st = next((x for x in reversed(self.steps) if x.get("id") == sid), None)
            if not st or st.get("phase") != "MEASURE":
                continue
            if st.get("error") or st.get("rejected"):
                continue
            n += 1
        return n

    def _points_got(self):
        """MEASURE 里「参数不同」的定位测量做了几处。

        去重是必要的：同一个位置量三遍仍然是「一处」。参数里裹着的 JSON 先解析再排序，
        否则 `["C017"]` 与 `"[\"C017\"]"` 会被当成两次不同的测量。

        只数「定位类」测量工具（见 _POINT_TOOLS）：`select` 换个 fields 列表也算参数不同，
        `calc` 换个加数也算 —— 把这两个算进来，T02 实测「13 处不同」，门控直接哑火。
        这不是「量了几处」，是「问了几次」。
        """
        seen, got = set(), 0
        for sid in self.measurements:
            st = next((x for x in reversed(self.steps) if x.get("id") == sid), None)
            if not st or st.get("phase") != "MEASURE" or st.get("error") or st.get("rejected"):
                continue
            if st.get("tool") not in _POINT_TOOLS:
                continue
            sig = (st.get("tool"), _canon_args(st.get("args")))
            if sig in seen:
                continue
            seen.add(sig)
            got += 1
        return got

    def _points_short(self):
        """卡上列了 N 个点位、实际只量了 M 处时返回 (M, N)，否则 None。

        只管纯测量任务：写层的 `p1_/p2_/p3_` 是**要摆到的位置**，不是「已经量过的点」，
        拿它当 MEASURE 的配额会逼 agent 在动手改之前就量三个还不存在的摆放。
        """
        need = self.card_points
        if not self.read_only or need < 2:
            return None
        got = self._points_got()
        return None if got >= need else (got, need)

    def _points_note(self):
        """写进上下文的「还差几处」——模型每轮都看得见，不靠它自己数账本。"""
        if self.phase != "MEASURE" or not self.read_only or self.card_points < 2:
            return None
        got = self._points_got()
        if got >= self.card_points:
            return None
        return ("任务卡的答案字段要求 %d 个点位，目前**参数不同**的测量只有 %d 处"
                "（同一处量几遍仍算一处）。缺的点位不会自己出现在结果里："
                "要么接着量，要么在 unknowns 里写明为什么量不了。" % (self.card_points, got))

    def _scene_fp(self):
        """当前场景的几何指纹（bbox / 顶点数，六位小数）。用于判「两次 emit 是不是同一份」。"""
        blob = json.dumps(self._geo_snapshot(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _advance(self, why):
        # 点数门控：卡上列了几个点位，就得有几处**参数不同**的测量。
        # 放在 gate 之前 —— 「量过至少一次」这条早就满足了，真正的缺口是「量得不够」。
        # 只提醒 2 次：有的点位确实量不出来（遮挡、观测不到），第三次按 agent 的判断放行，
        # 由它在 unknowns 里交代；无限拦会把「诚实报缺证」也堵死。
        short = self._points_short() if self.phase == "MEASURE" else None
        if short and self._points_rejects < 2:
            self._points_rejects += 1
            got, need = short
            self.gate_rejects += 1
            self.L.append("advance_rejected", {"phase": self.phase, "why": why,
                                               "points": {"got": got, "need": need},
                                               "board": self.context()["board"]})
            self.steps.append({
                "id": "gate", "phase": self.phase, "tool": "advance_phase",
                "rejected": True, "why": why,
                "obs": "任务卡的答案字段要求 %d 个点位，账本里**参数不同**的测量只有 %d 处"
                       "（同一处量几遍仍算一处）。缺的点位不会自己出现在结果里 —— "
                       "要么接着量，要么在 unknowns 里写明为什么量不了。"
                       "这是第 %d 次提醒，再提醒 %d 次后按你的判断放行。"
                       % (need, got, self._points_rejects, 2 - self._points_rejects)})
            return
        if not self._gate_pass():
            self.gate_rejects += 1
            self.L.append("advance_rejected", {"phase": self.phase, "why": why,
                                               "board": self.context()["board"]})
            need = {
                "SURVEY": "至少 load 一次",
                "IDENTIFY": "要么把题目点名的角色各压到唯一命中（至少 1 个），"
                            "要么用一次 select/pick 把全集确认下来（条数 = 实体总数）",
                "MEASURE": "至少完成一次测量（MEASURE 阶段的白名单工具）",
                "EDIT_PLAN": "先用 plan_edit 把主任务卡分解成 checklist（每项 tool/sids/target，"
                              "最后一项必须是 emit），再 advance_phase 进 EDIT",
                "VERIFY": "没有未消解的失败（补齐原失败缺的条目就算消解：条数要到位，"
                          "且原来那几件仍在结果里 —— 换一条路径证明同一件事同样算数）",
                "EDIT": "改了几何就必须 emit 落盘；纯测量任务由编排层自动 pass 占位",
                "DIFF": "编排层已自动算好 emit 前后 diff 报告并注入账本，agent 只需读报告",
                "REVALIDATE": "必须读回自己刚写出的那个文件再量",
            }.get(self.phase, "阶段目标未达成")
            self.steps.append({"id": "gate", "phase": self.phase, "tool": "advance_phase",
                               "rejected": True, "why": why,
                               "obs": "还不能进入下一阶段。这一阶段的判定是：%s。" % need})
            return
        i = self.phases.index(self.phase) if self.phase in self.phases else 0
        if self.phase == "RECOVER":
            target = self._recover_from or "IDENTIFY"
        else:
            target = self.phases[min(i + 1, len(self.phases) - 1)]
        # 纯测量任务没有写层可规划，跳过 EDIT_PLAN 直接进 EDIT（编排层在那里写 pass 占位）。
        # 只把 EDIT_PLAN 的门控设为恒过是不够的：模型看到阶段目标是「规划怎么改几何」，
        # 但自己根本没有要改的东西，于是既不 plan_edit 也不 advance，卡死在这一阶段 ——
        # 实测 T02（读层）53 轮停在 EDIT_PLAN，最后 declare_insufficient。
        if self.read_only and target == "EDIT_PLAN":
            target = "EDIT"
            why = (why or "") + "（纯测量任务跳过 EDIT_PLAN）"
        self.L.append("phase", {"from": self.phase, "to": target, "why": why})
        self.phase = target
        # 进 EDIT 时抓一份 emit 前的几何快照，作为 DIFF 阶段 emit 后对比的 before 基准。
        # 纯测量任务不需要快照（DIFF 自动 pass），跳过。
        if self.phase == "EDIT" and not self.read_only:
            self._edit_before_snap = self._geo_snapshot()
        # 进 DIFF 时编排层自动算 emit 前后几何 diff，注入账本供 VERIFY 引用。
        if self.phase == "DIFF":
            self._enter_diff()

    def _tick_recover(self):
        """自救阶段不该是无底洞：失败消解后连续两步成功就自动返回原阶段。"""
        if self.phase != "RECOVER":
            self._recover_n = 0
            return
        self._recover_n = getattr(self, "_recover_n", 0) + 1
        open_fail = any(not f.get("resolved") for f in self.failures)
        if not open_fail and self._recover_n >= 2:
            self.L.append("phase", {"from": "RECOVER", "to": self._recover_from or "IDENTIFY",
                                    "why": "失败已消解，自动返回"})
            self.phase = self._recover_from or "IDENTIFY"
            self._recover_n = 0

    def _enter_recover(self, step_id, kind, detail):
        if self.phase != "RECOVER":
            self._recover_from = self.phase
            self._recover_n = 0
            self.L.append("phase", {"from": self.phase, "to": "RECOVER",
                                    "why": "步骤 %s %s" % (step_id, kind)})
            self.phase = "RECOVER"

    # ------------------------------------------------------------ DIFF：编排层自动算

    def _geo_snapshot(self):
        """抓一份所有实体的关键几何量（sid → bbox/dims/体积/位置），用于 DIFF 前后对比。"""
        snap = {}
        try:
            for S in self.bus.scene:
                try:
                    lo, hi = S.bbox()
                    P = S.P
                    snap[S.sid] = {
                        "bbox_lo": [round(float(x), 6) for x in lo],
                        "bbox_hi": [round(float(x), 6) for x in hi],
                        "bbox_center": [round(float((lo[i] + hi[i]) / 2), 6) for i in range(3)],
                        "n_vert": int(len(P)),
                    }
                except Exception:
                    pass
        except Exception:
            pass
        return snap

    def _enter_diff(self):
        """Compare the edit baseline with the geometry read back from each export."""
        from tools.world import load

        self._diff_done = True
        changed, errors = [], []
        if not self.read_only:
            for path, (order, full_scene) in self._emitted_artifacts.items():
                try:
                    solids, _ = load(path)
                    if len(solids) != len(order):
                        raise ValueError("Exported entity count differs from emit record")
                    after = {}
                    for sid, solid in zip(order, solids):
                        lo, hi = solid.bbox()
                        after[sid] = {"bbox_lo": [round(float(x), 6) for x in lo],
                                      "bbox_hi": [round(float(x), 6) for x in hi]}
                    before = self._edit_before_snap or {}
                    if not full_scene:
                        before = {sid: before[sid] for sid in order if sid in before}
                    changed.extend(dict(change, artifact=path)
                                   for change in self._bbox_diff(before, after))
                except (ValueError, OSError, KeyError, IndexError) as exc:
                    errors.append({"path": path, "error": str(exc)})
        # 读回失败**不能**卡在 DIFF。`_gate_pass()` 对 DIFF 的判定就是 `_diff_done`，
        # 而 `_enter_diff()` 只在进 DIFF 那一刻跑一次 —— 置 False 就等于永久锁死该阶段，
        # 之后只能在 DIFF 里耗到预算耗尽（`_audit` 里那段「读回失败就退回 EDIT 重新导出」
        # 也就永远走不到，成了死代码）。
        # 所以这里一律放行，把错误留在报告里：DIFF/VERIFY 阶段模型在 board 上看得到，
        # 交卷时 `_audit` 会拿同一份 errors 驳回并把它退回 EDIT 重导 —— 那条路才是可恢复的。
        self._diff_done = True
        self._diff_report = {"changed": changed, "n_changed": len(changed),
                             "artifacts": list(self._emitted_artifacts), "errors": errors}
        if errors:
            self._diff_report["note"] = (
                "有产物读不回来（见 errors）：本次 diff 不完整。验收上等同于缺证 —— "
                "交卷会被驳回并退回 EDIT，请重新 emit 一份能读回的文件。")
        if self.read_only:
            self._diff_report["note"] = "read_only"
        self.steps.append({"id": "diff_auto", "phase": "DIFF", "tool": "diff_auto",
                           "why": "Compare the exported geometry with the edit baseline",
                           "obs": json.dumps(self._diff_report, ensure_ascii=False)})
        self.L.append("diff_computed", self._diff_report)

    @staticmethod
    def _bbox_diff(before, after_snap):
        # 对比：只看 bbox 是否变化
        changed = []
        for sid in sorted(set(list(before.keys()) + list(after_snap.keys()))):
            b = before.get(sid)
            a = after_snap.get(sid)
            if not b and not a:
                continue
            if not a:
                changed.append({"sid": sid, "change": "removed",
                                "bbox_lo_before": b["bbox_lo"], "bbox_hi_before": b["bbox_hi"]})
                continue
            if not b:
                changed.append({"sid": sid, "change": "added",
                                "bbox_lo_after": a["bbox_lo"], "bbox_hi_after": a["bbox_hi"]})
                continue
            # 两边都有：看 bbox 是否变
            bb_lo = b["bbox_lo"]
            bb_hi = b["bbox_hi"]
            ba_lo = a["bbox_lo"]
            ba_hi = a["bbox_hi"]
            moved = any(abs(bb_lo[i] - ba_lo[i]) > 1e-6 for i in range(3)) or \
                    any(abs(bb_hi[i] - ba_hi[i]) > 1e-6 for i in range(3))
            if moved:
                delta_lo = [round(ba_lo[i] - bb_lo[i], 6) for i in range(3)]
                delta_hi = [round(ba_hi[i] - bb_hi[i], 6) for i in range(3)]
                changed.append({
                    "sid": sid, "change": "bbox_changed",
                    "bbox_lo_before": bb_lo, "bbox_lo_after": ba_lo,
                    "bbox_hi_before": bb_hi, "bbox_hi_after": ba_hi,
                    "delta_lo": delta_lo, "delta_hi": delta_hi,
                    "dim_before": [round(bb_hi[i] - bb_lo[i], 6) for i in range(3)],
                    "dim_after": [round(ba_hi[i] - ba_lo[i], 6) for i in range(3)],
                })

        return changed

    def _flatten_numbers(self, obj, out):
        # 数值先过 sch.snap_number：观察里 4e-09 已经显示成 0，数池里若还留 4e-09，
        # 模型照抄 0.0 就会被判「无法追溯」。两边同一把尺子，比较才有意义。
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            out.append(float(sch.snap_number(obj)))
        elif isinstance(obj, str):
            # 模型经常把数写成字符串（"18.75"），早先直接跳过 —— 于是「写成字符串」
            # 就成了绕过审计的口子。这里把它当数字收进来，只认纯粹的数。
            s = obj.strip().replace(",", "")
            try:
                if s and (s[0] in "+-.0123456789"):
                    out.append(float(sch.snap_number(float(s))))
            except ValueError:
                pass
        elif isinstance(obj, dict):
            for v in obj.values():
                self._flatten_numbers(v, out)
        elif isinstance(obj, list):
            for v in obj:
                self._flatten_numbers(v, out)

    @staticmethod
    def _norm_evidence(ev):
        """evidence 必须是步骤 id 的列表。模型有时把它序列化成一个字符串交过来，
        早先会按字符遍历，报出「证据 [ 不存在」「证据 \" 不存在」几十条 ——
        一个格式问题变成六十条假指控，把真正的错因埋掉了。"""
        if ev is None:
            return []
        if isinstance(ev, str):
            s = ev.strip()
            try:
                j = json.loads(s)
                ev = j if isinstance(j, list) else [j]
            except Exception:
                ev = [x for x in re.split(r"[,，;；\s]+", s) if x]
        if not isinstance(ev, (list, tuple)):
            ev = [ev]
        out = []
        for e in ev:
            if isinstance(e, dict):
                e = e.get("step") or e.get("id") or ""
            e = str(e).strip().strip("\"'")
            if e and e not in out:
                out.append(e)
        return out

    def _audit(self, sid, ans):
        """答案里的每个数字必须能在某个证据步骤的输出里找到。找不到 = 编的。"""
        ev = self._norm_evidence(ans.get("evidence"))
        if self._diff_report and self._diff_report.get("errors"):
            self.audit_rejects += 1
            errors = self._diff_report["errors"]
            self.L.append("audit_reject", {"step": sid, "problems": errors})
            self.steps.append({"id": sid, "phase": self.phase, "tool": "answer",
                               "rejected": True, "obs": json.dumps(errors, ensure_ascii=False)})
            if self._audit_retry_left():
                self.L.append("phase", {"from": self.phase, "to": "EDIT",
                                        "why": "Re-export the artifacts that failed read-back"})
                self.phase = "EDIT"
            else:
                self._finish("AUDIT_FAILED")
            return

        # 写层硬门控：EDIT 已进过（有 emit 前快照）但没 emit 落盘 → 退回 EDIT。
        # 这是 T06 根因的最终兜底：收口窗口会把 MEASURE 直推到 VERIFY，绕过 EDIT；
        # agent 交了"目标坐标"而没实际改几何 → 这些坐标账本里没工具返回过 → 被审计拦下。
        # 只在 EDIT 真正进入过（`_edit_before_snap` 存在）时触发，不影响纯测量任务。
        if not self.read_only and getattr(self, "_edit_before_snap", None) and not self.emitted:
            problems_extra = (
                "本次任务要求改动几何，但 EDIT 阶段没有 emit 落盘 —— 你交的是"
                "「要改到哪」而不是「改完后的结果」。请回到 EDIT 阶段调编辑工具"
                "（stretch_axis/translate/rotate_axis/cut_plane）真正改动几何，"
                "然后 emit 写出模型文件，读回确认后再交卷。")
            self.audit_rejects += 1
            self.L.append("audit_reject", {"step": sid,
                                           "problems": ["未 emit 落盘，写层任务必须先编辑再交卷"],
                                           "n_evidence": len(ev)})
            self.steps.append({
                "id": "audit", "phase": self.phase, "tool": "answer",
                "rejected": True, "why": "未 emit 落盘",
                "obs": problems_extra,
            })
            if not self._audit_retry_left():
                self._finish("AUDIT_FAILED")
            else:
                self.L.append("phase", {"from": self.phase, "to": "EDIT",
                                        "why": "写层任务未 emit，退回编辑"})
                self.phase = "EDIT"
            return

        # evidence 收的是「步骤 id」，但整套提示都在教模型用 @步骤.字段.下标 的引用语法，
        # 于是它把 "@op_w5c.items" 直接写进 evidence 也就顺理成章。照字面判会把一个写法问题
        # 报成「证据不存在」——实测 T01 第 1 问在旋转副本上连续三次因此被拒、整轮判失败。
        # 这里按「先认全名，再退到 @ 后面的根 id」解析；改写过的也记一笔，不偷偷改。
        if ev:
            fixed = []
            for e in ev:
                if e in self.results:
                    fixed.append(e)
                    continue
                root = e.lstrip("@").split(".")[0].strip()
                if root and root in self.results:
                    self.L.append("evidence_normalized", {"from": e, "to": root})
                    fixed.append(root)
                else:
                    fixed.append(e)
            ev = fixed
        problems = []
        if not ev:
            problems.append("没有引用任何证据步骤")
        known = set(self.results)
        for e in ev:
            if e not in known:
                # 报出"最像的那几个现有 id"：模型常常引用一个自己以为做过、实际失败的步骤，
                # 只说"不存在"它会换个名字再试，三轮就把整轮判死。
                near = [k for k in known if k.startswith(e[:4]) or e.startswith(k[:4])]
                problems.append("证据 %s 不存在（那一步可能失败了，没有返回值）；"
                                "现有可引用的相近步骤：%s"
                                % (e, "、".join(sorted(near)[:3]) or "（无）"))

        pool = []
        for e in ev:
            if e in self.results:
                self._flatten_numbers(self.results[e], pool)

        ans = dict(ans, evidence=ev)          # 交出去的答案也统一成列表，别让下游再猜一次

        claims = []
        self._flatten_numbers(ans.get("values", {}), claims)
        ungrounded = []
        for c in claims:
            if c in (0.0, 1.0) and not pool:            # 计数类
                continue
            # 容差有两个来源，取宽的那个：
            #   a) 数值本身：相对 1e-6（够严，能抓住改写与错位）
            #   b) 观察精度：观察里的浮点被压到 4 位小数，模型照抄就是 4.1846。
            #      若只认 a)，模型「看得见的数」和「交得上的数」永远不一致 ——
            #      审计会稳定地判它编造，而它其实一字未改地抄了证据。实测踩过。
            #   b) 观察精度：观察层把浮点压到 sch.SLIM_ND 位（3 位），模型照抄就是 0.523。
            #      两边都按这个精度取整再比 —— 之前这里写死 4 位，而投影是 3 位，
            #      于是「copied 值」永远对不上，T09 连拒三次判 AUDIT_FAILED。
            # 观察有两条精度通道：批量投影是 3 位（SLIM_ND），单件直通是原值。
            # 模型会在两者之间混用 —— 同一个 0.814508… 它可能写 0.815（抄投影）
            # 或 0.8145（抄单件的原值再四舍五入）。两条都要认，否则同一个数
            # 会被拒到第三次（实测 T09 每次都因 0.8145 被拒 1~2 轮）。
            hit = any(abs(c - p) <= max(1e-9, 1e-6 * max(1.0, abs(c)))
                      or abs(round(p, sch.SLIM_ND) - round(c, sch.SLIM_ND)) <= 1e-9
                      or abs(round(p, 4) - c) <= 1e-9
                      for p in pool)
            if not hit:
                ungrounded.append(c)
        if ungrounded:
            problems.append("这些数字无法追溯到任何证据步骤：%s —— 用 calc 把派生量算一遍再提交；"
                            "审计只认工具返回过的数，你在脑子里算的减法不算证据" % ungrounded[:6])

        # 语义标签（门/窗/落地窗/无法区分…）的审计依据是族的 facts：
        # 标签集合不是我们写死的词表，而是"这些族的 facts 允许哪些词"的并集 ——
        # 所以这条规则对任何"分类型"任务都成立，也不含题目知识。
        vocab = set(SCOPE_LABELS)
        claims_lab = []
        for v in (ans.get("values") or {}).values():
            if isinstance(v, str) and v in vocab:
                claims_lab.append(v)
            elif isinstance(v, dict):
                claims_lab += [x for x in v.values() if isinstance(x, str) and x in vocab]
        if claims_lab and self.families:
            allowed = sorted({lab for f in self.families.values() for lab in f["label_scope"]})
            bad = [c for c in claims_lab if c not in allowed]
            if bad:
                detail = "；".join("%s→%s" % (k, "/".join(v["label_scope"]))
                                   for k, v in sorted(self.families.items()))
                problems.append("语义标签 %s 不在任何族允许的范围里（%s）—— 范围由族的 facts 定"
                                "（grounded / 下框 / 扇），不是由形状定的；按 SYSTEM 4c 重新选词，"
                                "或补一次覆盖所有墙的 assembly" % (bad, detail))
            if not any(e in self.assembly_steps for e in ev):
                problems.append("给了语义标签却没引用算族的那个步骤（%s）—— 标签的证据是族的 facts，"
                                "把族那一步写进 evidence" % (self.assembly_steps[-1] if self.assembly_steps else "assembly"))

        # 空答案不算交卷。审计原来只管「数字有没有出处」，于是「什么都不写」天然通过 ——
        # 实测 T09 有一次 54 轮后交了 {"values": {}}，状态还是 OK。这不是证据不足，是没干活：
        # 真的量不出来应该走 declare_insufficient（终态 INSUFFICIENT_EVIDENCE），
        # 而不是用空 dict 换一个绿色的 OK。走统一出口，三次都空就判 AUDIT_FAILED。
        # values 里只有 note/notes 这类自述字段，等于交了一个「指针」而不是结论。
        # 实测 T09 交过 {"note": "见 entities / multi_part / ..."} —— 它以为前面已经写过，
        # 实际一次都没交。空答案被拒之后，这是它对审计的第二条绕路。
        _META = {"note", "notes", "说明", "comment", "remark"}

        def _substantive(xs):
            """values 里有没有真正的结论：至少一个不是 None / 空串 / 占位词。

            实测 T02 交过 box_edge_m=null、sphere_radius_m=null —— 键名齐全，值全是 null。
            审计只管「数字有没有出处」，null 不是数字，于是拦不住；它看起来像交了答案，
            实际一个量都没给。T08 交了 chair_shift_m="未知"，同一类。
            """
            return any(not _is_placeholder(x) for x in xs.values())
        _vals = ans.get("values")
        if isinstance(_vals, dict) and _vals and set(_vals) <= _META:
            problems.append("values 里只有说明文字（%s），没有结论本身 —— 把结果写到具体键上"
                            "（键名见任务卡的「答案字段名」），note 只能作为附注"
                            % "/".join(sorted(_vals)))
        if isinstance(_vals, dict) and _vals and not _substantive(_vals):
            problems.append("values 里的键都在，但值全是 null / 空 / 「未知」—— 这不算交卷。"
                            "量出来就写数（每个数要有工具出处），量不出来就把这一项写进 unknowns")
        # 「量到了却填 null / 占位词」：这不是编造（审计本来就拦编造），是**交付断层**。
        # live_1126_103948 三道 distance 全成功、angle 给出 acute_deg=65，交卷时这几个键却
        # 全是 null，unknowns 的理由是「工具未返回可用数值」—— 与账本直接矛盾。
        # 拒两次而不是一次：T08 交 chair_shift_m="未知" 被拒一次后原样再交，第二次就放过去了，
        # 于是 status=OK 而答案里三个关键量都是「未知」。有些项确实量不出来，但那种情况
        # 该写进 unknowns 说明缺哪一步，而不是在数值键上留一个占位词 —— 所以给它两版去改。
        if isinstance(_vals, dict) and _vals and self._has_numbers() and self._null_rejects < 2:
            nulls = [k for k, x in _vals.items()
                     if _is_placeholder(x) and not (k == "unknowns" and x == [])]
            if nulls:
                self._null_rejects += 1
                problems.append(
                    "这些键是 null：%s。但本次运行已经量出过数（下面这些是工具原样返回的）：\n%s\n"
                    "能对上就直接填进去；确实没有对应量的，把 unknowns 的理由改写成"
                    "「缺哪个工具/哪一步做不到」——不要写「工具未返回可用数值」，账本里它们返回了。"
                    % ("/".join(nulls[:6]), self._draft_board(limit=8) or "（无）"))

        if not isinstance(_vals, dict) or not _vals:
            problems.append("答案的 values 是空的 —— 空答案不算交卷。把结论写进 values"
                            "（键名见任务卡的「答案字段名」）；确实量不出来就调 "
                            "declare_insufficient 说明缺什么，那是一个诚实的终态")

        # 第五道：**有数没整理进 values**。前面四道各拦一种「没交」：空 / 全 null /
        # 只有 note / 键全在值全空。这条拦最隐蔽的一种——values 非空、有字符串结论，
        # 但**一个可核对的数值都没写进去**（claims 为空），而本次运行明明量出过数。
        # 实测 T02 交了 {"probe": "check"}：sphere_region 早返回过 radius=1.0、
        # select 早返回过 box_lo/hi（正方体边长 2.5），可它一个数都没往 values 里搬，
        # 顺手写了个探针字符串就交卷。审计四道检查全放行（不是空、不全 null、有实质、
        # 不全是 note），于是「OK 但缺量」。这里按 claims 为空判：量出过数却一个没交，
        # 贴 draft board 让它把数整理进去。拒两次，且**用自己的计数器**——
        # 之前它和「填 null」共用 _null_rejects：任一条先触发就把另一条的额度吃掉，
        # 于是「全 null」那条拦过之后，这条永远不会再响（反之亦然）。两个独立检查
        # 共用一个额度，等于只有一条真正生效。
        # 纯识别任务（如 T09）的 values 是语义标签、没有数值，不触发这条（claims 为空
        # 但 _has_numbers 也为空，或者标签算结论不算 claims）。
        if (isinstance(_vals, dict) and _vals and not claims
                and self._has_numbers() and self._draft_rejects < 2):
            self._draft_rejects += 1
            board = self._draft_board(limit=8)
            problems.append(
                "values 里一个可核对的数值都没写（只有一个字符串/说明）。但本次运行已经量出过数：\n%s\n"
                "把量到的数整理进 values 的具体键（键名见任务卡的「答案字段名」），每个数要有工具出处；"
                "确实是语义/定性结论的写标签，确实量不出来的写进 unknowns 并说明缺什么。"
                % (board or "（无）"))

        problems = list(dict.fromkeys(problems))[:8]

        # 第六道：**卡面点名的键不齐**。前五道拦的是「没交/交的是空壳」，
        # 这一道拦「只交了一部分就喊完成」——T04 有一轮只交 room_count/furniture_count/
        # door_count 三个计数、其余全缺，前五道全放行（非空、不全 null、有实质、不是纯 note、
        # claims 非空），于是 status=OK 而题目要求的答案一个都没给。
        # 判据直接来自任务卡表格（card_field_groups），编排层不认识任何具体字段名。
        # 给模型两条出口：把键补上，或把缺的那项写进 unknowns 点名说明缺什么。
        n_before_keys = len(problems)
        if (self.card_fields and self._cardkey_rejects < 2
                and isinstance(_vals, dict) and _vals):
            miss = self._missing_card_keys(ans)
            if miss:
                self._cardkey_rejects += 1
                problems.append(
                    "任务卡「答案字段名」表点名的这些键在答案里没有：%s。"
                    "这是交付不全，不是数值错误 —— 已经量到的按卡上的键名填进去"
                    "（每个数要有工具出处）；确实量不到的，把该键写进 unknowns 并说明缺哪一步，"
                    "不要只是不写。%s"
                    % ("、".join(miss[:12]),
                       ("可用的数：\n" + self._draft_board(limit=6)) if self._has_numbers() else ""))

        if problems:
            # 回退到 VERIFY 而不是 MEASURE —— 看着不直觉，但 MEASURE 的白名单里**没有 answer**：
            # 退回 MEASURE 之后要再走 MEASURE→EDIT→DIFF→VERIFY→REPORT 四步才能重新交卷，
            # 每次驳回多烧 4 轮（T03 一轮里被驳 6 次）。VERIFY 有全部测量工具也有 answer，
            # 「补量 + 重交」在这一阶段都能做完。代价是「退回复核」这个说法会被读成
            # 「再复核一遍」，所以缺键时得把「这不是复核，是补量」明写进驳回理由。
            if len(problems) > n_before_keys and n_before_keys == 0:
                problems[-1] += ("\n退回复核阶段不是「再审一遍已有结论」：这些键多半是**根本没量**。"
                                 "复核阶段工具是齐的（distance / footprint / proj_area / "
                                 "fit_sphere / solve_section_height / calc 都在），"
                                 "把缺的每一个量出来、按卡上的键名填进 values，再 answer。")
            self.audit_rejects += 1
            self.L.append("audit_reject", {"step": sid, "problems": problems,
                                           "n_evidence": len(ev)})
            self.steps.append({"id": "audit", "phase": self.phase, "tool": "answer",
                               "rejected": True, "why": "答案未被接受",
                               "obs": "；".join(problems)})
            if not self._audit_retry_left():
                self._finish("AUDIT_FAILED")
            else:
                self.L.append("phase", {"from": self.phase, "to": "VERIFY",
                                        "why": "答案审计未通过，退回复核"})
                self.phase = "VERIFY"
            return

        self.answer = ans
        self.status = "OK"
        self.L.append("answer_accepted", {"step": sid, "n_evidence": len(ev),
                                          "n_claims": len(claims),
                                          "unknowns": len(ans.get("unknowns") or [])})

    # ------------------------------------------------------------ 收尾

    def _unemitted_changes(self):
        """自上次成功落盘以来、还没被 emit 带出去的几何改动：[(tool, "C001,C002"), ...]。

        按**账本**算，不看内存状态 —— 因为要回答的问题正是「现在 reset 一下会丢掉什么」，
        而 reset 之后内存里已经看不出丢的是什么了。落盘成功就清零：emit 之前的改动已经
        在磁盘上留了副本，reset 抹掉内存场景不影响那份证据（工具的 degrade 说明就是这么写的）。
        """
        out = []
        for st in self.steps:
            tool = st.get("tool")
            if st.get("rejected") or st.get("error"):
                continue
            if tool == "emit":
                if '"path"' in str(st.get("obs") or ""):
                    out = []                       # 落盘成功 → 之前的改动都有副本了
                continue
            if tool in EDIT_TOOLS and tool not in ("reset", "duplicate"):
                a = st.get("args")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except Exception:
                        a = {}
                out.append((tool, ",".join(sorted(_arg_sids(a or {}))) or "—"))
        return out

    def _missing_card_keys(self, ans):
        """答案里缺了任务卡点名的哪些键。

        认几个出处，任一命中就算「有」：
          ① values 顶层键；② values 里一层嵌套 dict 的键（模型常把某项打包成子对象）；
          ③ 答案对象自带的顶层字段（unknowns 这类不在 values 里的）；
          ④ unknowns 的文字里点到了这个键 —— 「确实量不出来、缺哪一步」是诚实交代，
             不该因为没把键写进 values 就被判成交付不全；
          ⑤ evidence 里点到的同名字段不算（那是步骤，不是结论）。
        """
        if not self.card_fields:
            return []
        vals = ans.get("values") if isinstance(ans.get("values"), dict) else {}
        have = set()

        def walk(d, depth=0):
            if not isinstance(d, dict):
                return
            for k, v in d.items():
                if isinstance(k, str):
                    have.add(k)
                if depth < 1 and isinstance(v, dict):
                    walk(v, depth + 1)

        walk(vals)
        have |= {k for k in ans if isinstance(k, str)}
        unknown_blob = json.dumps(ans.get("unknowns") or [], ensure_ascii=False)
        miss = []
        for grp in self.card_fields:
            for k in grp:
                if k in have or k in unknown_blob:
                    continue
                miss.append(k)
        return miss

    def _audit_retry_left(self):
        """审计判不合格后，还值不值得再让它改一版。

        判据从「拒了几次」换成「还剩多少预算」，理由来自实测：T03 连拒三次就判死，
        可每轮被拒的集合都在收敛（6 项 → 4 项 → 2 项），当时只用掉 41/180 轮 ——
        再给两版它很可能就过了，而按次数判死等于把「正在收敛」误判成「不会改」。
        反过来，次数本身仍需要一个上限：卡住之后再多的轮次也只会退半步。

        两条都要满足：没到绝对上限，且预算（轮次 + 墙钟）都还有余量。
        """
        if self.audit_rejects >= self._audit_reject_max:
            return False
        if self.hard_turns - self.turn <= 4:
            return False
        return (time.time() - self.t0) < (self.hard_wall - 15.0)

    def _in_grace(self):
        """本次运行是否落在了容错区（声明预算 < 实际轮次/时长 ≤ 终止预算）。"""
        return (self.turn > self.max_turns
                or (time.time() - self.t0) > self.wall_budget)

    def _end_status(self, default):
        """收尾状态按「被什么挡住」定名，而不是笼统的一律 POLICY_EXHAUSTED。
        评委看状态字就该知道是门控拦了、审计拦了，还是单纯没步数了。

        容错区规则：
          - answer 已交（answer 非 None）→ 永远 OK，容错区超时不算失败；
          - 落在容错区（声明预算 < 实际 ≤ 终止预算）且没交卷 → BUDGET_OVERRUN
            （不是纯失败，是"差一点点没做完"，供事后评估减分）；
          - 其余路径不变。
        """
        if self.answer is not None:
            return "OK"
        if self.audit_rejects:
            return "AUDIT_FAILED"
        if self.gate_rejects:
            return "GATE_BLOCKED"
        # 容错区：轮次已超声明预算但仍在终止预算内
        if self.turn > self.max_turns and default == "BUDGET_EXHAUSTED":
            return "BUDGET_OVERRUN"
        return default

    def _finish(self, status):
        self.status = status
        self.L.append("agent_end", {"status": status, "turn": self.turn,
                                    "phase": self.phase,
                                    "in_grace": self._in_grace(),
                                    "elapsed_s": round(time.time() - self.t0, 2)})

    def report(self):
        return {
            "status": self.status,
            "turns": self.turn,
            "phase": self.phase,
            "elapsed_s": round(time.time() - self.t0, 3),
            # 容错区标记：跑了超出声明预算但在终止预算内。前端/评估脚本用这个字段
            # 在效能评分里减分（超预算未交卷 → overrun=True, status=BUDGET_OVERRUN）
            "overrun": self._in_grace(),
            "declared_turns": self.max_turns,
            "hard_turns": self.hard_turns,
            "answer": self.answer,
            "steps": self.steps,
            "roles": self.roles,
            "failures": self.failures,
            "gate_rejects": self.gate_rejects,
            "audit_rejects": self.audit_rejects,
            "forced": self.forced,
            "role_evidence": self.role_evidence,
            "insufficient": getattr(self, "insufficient", None),
        }
