# -*- coding: utf-8 -*-
"""test_orch.py — 编排层改动的离线单测（不调用任何模型）。

这里验的四条，都是「账本里出现过几十次」的具体错法，改完后必须能在不花 token
的情况下证明它确实被接住了：

  1. @load 这种「按工具名引用」→ 解析到实际步骤（账本 37 次）
  2. @all.items 这种「字段名猜错」→ 按别名解析并回报正式字段（账本 22 次）
  3. parts 拆完父件消失 → 返回 removed，后续「场景里没有」能说出拆到哪去了（账本 87 次）
  4. 收口窗口 → 预算将尽时自动进 VERIFY 并给出交卷提示（T06 类「算对没交」）

跑法：python test_orch.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.runtime import Bus
from tools.world import Solid
from tools.shape import t_parts
import tools.ops  # noqa: F401 — 注册全部工具（含 EDIT_TOOLS：stretch_axis/translate 等）
from agent.loop import Loop

ok = fail = 0


def check(name, got, want):
    global ok, fail
    if got == want:
        ok += 1
        print("OK   %s" % name)
    else:
        fail += 1
        print("FAIL %s\n     got  %r\n     want %r" % (name, got, want))


def ledger():
    class L(list):
        def append(self, kind, payload=None):
            list.append(self, {"kind": kind, "payload": payload})
    return L()


# ---------------------------------------------------------------- 1. 引用别名
bus = Bus(ledger())
results = {"all": {"meta": {"path": "x"}, "solids": [{"sid": "C001"}], "n": 1}}
toolmap = {"all": "load"}
check("@load.solids → 解析到 all",
      bus.resolve("@load.solids", results, toolmap), [{"sid": "C001"}])
check("别名记了一笔", bus.notes and bus.notes[0]["to"], "all")

bus.notes = []
check("@Load 大小写也认",
      bus.resolve("@Load.solids", results, toolmap), [{"sid": "C001"}])

# 意图不唯一时不乱猜：两处 load 才出现过，取最近一次（后写覆盖）
results2 = {"all": {"solids": [1]}, "all_2": {"solids": [2]}}
check("@load 取最近一次", bus.resolve("@load.solids", results2, {"all": "load", "all_2": "load"}), [2])

# 完全无解的引用：报错里要带「已完成步骤 + 工具名」，而不是只丢一句 KeyError
try:
    bus.resolve("@nope.solids", results, toolmap)
    print("FAIL 无解引用应当报错")
    fail += 1
except KeyError as e:
    check("无解引用报错含步骤与工具名", ("all(load)" in str(e)), True)

# ---------------------------------------------------------------- 2. 字段别名
bus.notes = []
check("@all.items → 用 solids 解析", bus.resolve("@all.items", results, toolmap), [{"sid": "C001"}])
check("字段别名记了正式名", bus.notes[0]["to"], "solids")

# ---------------------------------------------------------------- 3. parts 拆件
def tetra(offset):
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) + offset
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    return P, F


P1, F1 = tetra(np.zeros(3))
P2, F2 = tetra(np.array([5.0, 0, 0]))
bus3 = Bus(ledger())
bus3.scene = [Solid("C017", "chair", np.vstack([P1, P2]), np.vstack([F1, F2 + 4]))]
out = t_parts(bus3, "C017")
check("parts 返回 removed 映射", out.get("removed"), {"C017": ["C017.1", "C017.2"]})
check("parts 后父件不在场景", [s.sid for s in bus3.scene], ["C017.1", "C017.2"])
check("原 sid 重新走工具时报错指出拆到哪",
      "拆分为 C017.1/C017.2" in bus3.missing_msg("C017"), True)
check("keep_original 时不动场景", t_parts(bus3, "C017.1", keep_original=True).get("removed"), None)
# 只有一个连通分量：不该换号（换号会把后续引用全打断，而场景一点没变）
bus4a = Bus(ledger())
bus4a.scene = [Solid("C018", "box", *tetra(np.zeros(3)))]
one = t_parts(bus4a, "C018")
check("单件不换号", [x.sid for x in bus4a.scene], ["C018"])
check("单件返回 n=1 且不报 removed", (one["n"], one.get("removed")), (1, None))

# ---------------------------------------------------------------- 4. 收口窗口
class FakePolicy:
    kind = "fake"

    def decide(self, ctx):
        return None


bus4 = Bus(ledger())
loop = Loop(bus4, ledger(), FakePolicy(), "card", "card.md", "m.ifc",
            max_turns=100, wall_budget=600.0)
loop.turn = 10
check("早期不触发收口", loop._maybe_close(), False)
loop.turn = 92   # 剩余 8 轮
check("还没量过就不催交卷", loop._maybe_close(), False)
loop.measurements = ["w1"]
check("剩余 8 轮触发收口", loop._maybe_close(), True)
# 非写层任务（没进过 EDIT）收口先进 EDIT，逼它改几何再 emit，而不是直接进 VERIFY 交卷
check("收口后阶段进 EDIT（写层任务）", loop.phase, "EDIT")
check("收口提示写明剩余轮次", "只剩 8 轮" in (loop.closing_note or ""), True)
check("只触发一次", loop._maybe_close(), False)

# 草稿板：把已量到的数摆出来（「算对没交」的直接对策）
bus6 = Bus(ledger())
loop6 = Loop(bus6, ledger(), FakePolicy(), "card", "card.md", "m.ifc", max_turns=100)
loop6.steps = [{"id": "w1", "phase": "MEASURE", "tool": "distance",
                "args": '{"a": "C011", "b": "C002"}', "obs": '{"distance": 4.8, "m": 4.8}'},
               {"id": "w2", "phase": "MEASURE", "tool": "footprint",
                "args": '{"sid": "C017"}', "obs": '{"area": 0.23, "value": 0.23}'}]
loop6.measurements = ["w1", "w2"]
bd = loop6._draft_board() or ""
check("草稿板列出步骤与数值", ("w1" in bd and "4.8" in bd and "0.23" in bd), True)
check("草稿板不去重成一条", bd.count("→"), 2)

# 录制回放不受收口影响（否则验收链会漂移）
class FakeRec:
    kind = "recorded"
    def decide(self, ctx): return None


bus7 = Bus(ledger())
loop7 = Loop(bus7, ledger(), FakeRec(), "card", "card.md", "m.ifc", max_turns=40)
loop7.turn = 38
loop7.measurements = ["w1"]
check("回放模式不触发收口", loop7._maybe_close(), False)

# 已交卷就不该再催
bus5 = Bus(ledger())
loop5 = Loop(bus5, ledger(), FakePolicy(), "card", "card.md", "m.ifc", max_turns=100)
loop5.turn = 95
loop5.answer = {"values": {"x": 1}}
check("已交卷不触发收口", loop5._maybe_close(), False)

# ---------------------------------------------------------------- 5. 量到了却填 null
bus8 = Bus(ledger())
loop8 = Loop(bus8, ledger(), FakePolicy(), "card", "card.md", "m.ifc", max_turns=70)
loop8.steps = [{"id": "d1", "phase": "MEASURE", "tool": "distance",
                "args": '{"a": "C017", "b": "C011"}',
                "obs": '{"value": 0.6965, "unit": "m", "edge_pairs_evaluated": 45}'}]
loop8.measurements = ["d1"]
loop8.results["d1"] = {"value": 0.6965}
ans = {"values": {"chair": "C017", "min_distance_chair_to_door_leaf_m": None},
        "unknowns": ["距离：distance 工具调用未返回可用数值"],
        "evidence": ["d1"]}
check("账本里有数 → 有 _has_numbers", loop8._has_numbers(), True)
loop8._audit("a1", ans)
check("半空答案被拒一次", loop8.audit_rejects, 1)
rej = [x for x in loop8.steps if x.get("id") == "audit"][-1]
check("驳回理由里带着实测值", "0.6965" in rej["obs"], True)
# 原样再交一次仍被拒：null 一个字没改，还是不算交卷。
# （旧策略是「只拒一次、第二次放过」—— 实测 T08 就是靠这个把 chair_shift_m="未知"
#   蒙过去的：status=OK，三个关键量全是「未知」。现在给两版去改。）
loop8._audit("a2", ans)
check("原样再交仍被拒", loop8.audit_rejects, 2)
# 把量到的数填进去就放行
loop8._audit("a3", {"values": {"chair": "C017", "min_distance_chair_to_door_leaf_m": 0.6965},
                    "unknowns": [], "evidence": ["d1"]})
check("补上数值后放行", loop8.audit_rejects, 2)

# 7o. 第五道审计：有数没整理进 values —— claims 为空（一个可核对数值都没写）但量出过数
#     实测 T02 交 {"probe":"check"}（只有字符串探针、n_claims=0），四道检查全放行、漏网。
lp_m = Loop(Bus(ledger()), ledger(), FakePolicy(), "card", "card.md", "m.ifc", max_turns=70)
lp_m.steps = [{"id": "sr1", "phase": "MEASURE", "tool": "sphere_region",
               "args": '{"items": "C001"}',
               "obs": '{"relation": "完全在区域内", "radius": 1.0, "sphere_center": [-5.25, 0.0, 1.25]}'}]
lp_m.measurements = ["sr1"]
lp_m.results["sr1"] = {"radius": 1.0}
check("账本有数但答案无数值 → _has_numbers", lp_m._has_numbers(), True)
# answer 只有探针字符串、没有任何数值（claims 为空）→ 第五道拦下、贴 draft board
ans_probe = {"values": {"probe": "check"}, "unknowns": [], "evidence": ["sr1"]}
lp_m._audit("a1", ans_probe)
check("有数没整理进 values 被拒一次", lp_m.audit_rejects, 1)
rej = [x for x in lp_m.steps if x.get("id") == "audit"][-1]
check("驳回理由指出缺可核对数值", "一个可核对的数值都没写" in rej["obs"], True)
check("驳回理由贴了已量到的数", "radius" in rej["obs"], True)
# 补上数值后放行
lp_m._audit("a2", {"values": {"sphere_radius_m": 1.0}, "unknowns": [], "evidence": ["sr1"]})
check("整理进数值后放行", lp_m.audit_rejects, 1)
# 纯识别任务（无数值结论、_has_numbers 为空）不触发这条
lp_i = Loop(Bus(ledger()), ledger(), FakePolicy(), "card", "card.md", "m.ifc", max_turns=70)
lp_i.steps = [{"id": "sel1", "phase": "IDENTIFY", "tool": "select",
               "args": '{"items": "C004"}', "obs": '{"n": 1}'}]
lp_i.results["sel1"] = {"n": 1}   # 证据要存在，否则先撞「证据不存在」而非第五道
lp_i._audit("a1", {"values": {"door": "C011"}, "unknowns": [], "evidence": ["sel1"]})
check("纯识别任务无数值不触发第五道", lp_i.audit_rejects, 0)

# 常驻测量板：VERIFY/REPORT 才有
loop8.phase = "MEASURE"
check("测量阶段不贴板", loop8.context()["measured"], None)
loop8.phase = "VERIFY"
check("复核阶段贴板", "0.6965" in (loop8.context()["measured"] or ""), True)

# ---------------------------------------------------------------- 6. 预算分层 + 容错区
# 声明预算（max_turns）驱动收口提示；终止预算（hard_turns）驱动 while 硬停。
# 容错区 = [max_turns, hard_turns)：超声明但未到硬停，不直接停，打 overrun 标记供评估减分。

def mk_loop(max_turns=40, wall=180.0, grace=None, gwall=None, **kw):
    b = Bus(ledger())
    return Loop(b, ledger(), FakePolicy(), "card", "card.md", "m.ifc",
                max_turns=max_turns, wall_budget=wall,
                grace_turns=grace, grace_wall=gwall, **kw)

# 6a. 默认容错：声明 40 → 硬停 1.5×（至少 +10）
lp = mk_loop(40, 180.0)
check("默认硬停 = max(1.5×, +10)", lp.hard_turns, max(int(40 * 1.5), 40 + 10))
check("默认硬停墙钟 = max(1.5×, +60)", lp.hard_wall, max(180.0 * 1.5, 180.0 + 60.0))

# 6b. 显式容错：声明 40 + grace 8 → 硬停 48
lp2 = mk_loop(40, 180.0, grace=8, gwall=30.0)
check("显式容错轮数", lp2.hard_turns, 48)
check("显式容错墙钟", lp2.hard_wall, 210.0)

# 6c. 收口提示仍用声明预算（左=声明-当前），不随硬停漂移
lp3 = mk_loop(100, 600.0)
lp3.turn = 92
lp3.measurements = ["w1"]
lp3._maybe_close()
check("收口窗口相对声明预算", "只剩 8 轮" in (lp3.closing_note or ""), True)

# 6d. 主循环硬停判据：turn 到达 hard_turns 边界才算 BUDGET_EXHAUSTED
#     （用 _in_grace 判断是否落在容错区）
lp4 = mk_loop(40, 180.0, grace=8)
lp4.turn = 45   # 已超声明 40，未到硬停 48
check("turn=45 落在容错区", lp4._in_grace(), True)
check("容错区未交卷 → BUDGET_OVERRUN",
      lp4._end_status("BUDGET_EXHAUSTED"), "BUDGET_OVERRUN")

lp4.turn = 48   # 到达硬停边界
check("turn=48 仍算容错区（含边界）", lp4._in_grace(), True)
check("边界未交卷 → BUDGET_OVERRUN",
      lp4._end_status("BUDGET_EXHAUSTED"), "BUDGET_OVERRUN")

# 6e. 已交卷即使超预算也改判 OK（不因超时判失败）
lp5 = mk_loop(40, 180.0, grace=8)
lp5.turn = 46
lp5.answer = {"values": {"x": 1}}
check("超预算但已交卷 → OK", lp5._end_status("BUDGET_EXHAUSTED"), "OK")
check("report 里 overrun 标记为真", lp5.report()["overrun"], True)

# 6f. 未超声明预算 → 不在容错区，正常 BUDGET_EXHAUSTED
lp6 = mk_loop(40, 180.0, grace=8)
lp6.turn = 40   # 恰好等于声明（未超）
check("turn=40 未超声明", lp6._in_grace(), False)
check("未超声明耗尽 → BUDGET_EXHAUSTED",
      lp6._end_status("BUDGET_EXHAUSTED"), "BUDGET_EXHAUSTED")

# 6g. report 暴露预算字段
rp = lp2.report()
check("report 带 declared_turns", rp["declared_turns"], 40)
check("report 带 hard_turns", rp["hard_turns"], 48)

# ---------------------------------------------------------------- 7. EDIT_PLAN 规划 + checklist
# 写层任务先 plan_edit 出 checklist 再进 EDIT 逐项执行，最后一项 emit；
# EDIT 内同一处改动重复 ≥2 次判空转。这是防「左挪 1mm 右挪 1mm」死循环的核心。

def mk_editloop():
    """构造一个已进 EDIT_PLAN 的写层 loop（非 read_only）。"""
    b = Bus(ledger())
    lp_ = Loop(b, ledger(), FakePolicy(), "card", "card.md", "m.ifc",
               max_turns=60, wall_budget=300.0, read_only=False)
    lp_.phase = "EDIT_PLAN"
    return lp_

# 7a. EDIT_PLAN 阶段在白名单里，且只允许 plan_edit + advance_phase
from agent.loop import PHASE_TOOLS
check("PHASES 含 EDIT_PLAN（MEASURE 后）", PHASE_TOOLS.get("EDIT_PLAN"),
      {"plan_edit", "advance_phase"})

# 7b. EDIT_PLAN 门控：没规划时被拒
lp_e = mk_editloop()
check("EDIT_PLAN 未规划门控被拒", lp_e._gate_pass(), False)

# 7c. plan_edit 合法 checklist → 存下并过门控
lp_e._dispatch({"tool": "plan_edit", "checklist": [
    {"tool": "stretch_axis", "sids": ["C004", "C006"], "target": "净宽 4.8→6.0"},
    {"tool": "translate", "sids": ["C007"], "target": "右墙随动 +1.2"},
    {"tool": "reopen_round", "sids": ["C006"], "target": "方窗改同面积圆窗"},
    {"tool": "emit", "sids": [], "target": "落盘"},
]})
check("plan_edit 存下 checklist（4 项）", len(lp_e.edit_checklist), 4)
check("EDIT_PLAN 规划后门控放行", lp_e._gate_pass(), True)
check("checklist 首项 tool", lp_e.edit_checklist[0]["tool"], "stretch_axis")

# 7d. plan_edit 拒绝空 checklist
lp_e2 = mk_editloop()
lp_e2._dispatch({"tool": "plan_edit", "checklist": []})
check("空 checklist 被拒（不存）", lp_e2.edit_checklist, [])

# 7e. plan_edit 拒绝最后一项非 emit
lp_e3 = mk_editloop()
lp_e3._dispatch({"tool": "plan_edit", "checklist": [
    {"tool": "stretch_axis", "sids": ["C004"], "target": "x"},
]})
check("最后一项非 emit 被拒", lp_e3.edit_checklist, [])

# 7f. plan_edit 拒绝非法工具（answer 不在 EDIT 白名单）
lp_e4 = mk_editloop()
lp_e4._dispatch({"tool": "plan_edit", "checklist": [
    {"tool": "answer", "sids": [], "target": "x"},   # answer 不在 EDIT 白名单
    {"tool": "emit", "sids": [], "target": "落盘"},
]})
check("非 EDIT 工具被拒", lp_e4.edit_checklist, [])

# 7g. EDIT_PLAN → EDIT 推进后，context() 带 checklist 进度
lp_e._advance("规划完成")
check("规划后推进到 EDIT", lp_e.phase, "EDIT")
cl = lp_e.context()["checklist"]
check("EDIT 阶段 context 带 checklist", (cl is not None and "☐" in cl and "emit" in cl), True)

# 7h. EDIT 内 checklist 打勾：edit 动作匹配 tool+sids 即标记完成
#     用真实几何场景（stretch_axis 要真正跑到成功返回，checklist 逻辑才在 out 分支里被触发）
from tools.world import Solid as _Solid
_box = _Solid("C004", "floor",
              np.array([[0,0,0],[4.8,0,0],[4.8,4,0],[0,4,0],
                        [0,0,.12],[4.8,0,.12],[4.8,4,.12],[0,4,.12]], float),
              np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                        [0,4,5],[0,5,1],[1,5,6],[1,6,2],
                        [2,6,7],[2,7,3],[3,7,4],[3,4,0]], int))
lp_e.bus.scene = [_box]
lp_e._dispatch({"tool": "stretch_axis", "args": {"sids": ["C004"], "axis": 0,
                                                 "anchor_side": "lo", "delta": 1.2},
                "why": "加宽房间"})
check("stretch_axis 命中 checklist [0]", 0 in lp_e._edit_done, True)

# 7i. EDIT 内同一处改动重复 ≥2 次判空转（左挪右挪死循环）
lp_f = mk_editloop()
lp_f.phase = "EDIT"
lp_f._edit_before_snap = {}
lp_f.edit_checklist = [
    {"tool": "translate", "sids": ["C007"], "target": "x", "done": False},
    {"tool": "emit", "sids": [], "target": "落盘", "done": False},
]
_box2 = _Solid("C007", "wall",
               np.array([[0,0,0],[0.2,0,0],[0.2,4,0],[0,4,0],
                         [0,0,3],[0.2,0,3],[0.2,4,3],[0,4,3]], float),
               np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                         [0,4,5],[0,5,1],[1,5,6],[1,6,2],
                         [2,6,7],[2,7,3],[3,7,4],[3,4,0]], int))
lp_f.bus.scene = [_box2]
for _ in range(2):
    lp_f._dispatch({"tool": "translate", "args": {"sids": ["C007"], "delta": [0.001, 0, 0]},
                    "why": "微调右墙"})
warns = [e for e in lp_f.L if e.get("kind") == "edit_loop_warn"]
check("同一处改动重复 2 次触发空转警告", len(warns) >= 1, True)

# 7j. plan_edit 清单没变时触发收紧提示（plan_unchanged）+ plan_note 进上下文
lp_g = mk_editloop()
cl7j = [
    {"tool": "stretch_axis", "sids": ["C004", "C006"], "target": "净宽"},
    {"tool": "emit", "sids": [], "target": "落盘"},
]
lp_g._dispatch({"tool": "plan_edit", "checklist": cl7j})
check("首次 plan_edit 无收紧提示", lp_g.plan_note, None)
first_plan_events = [e for e in lp_g.L if e.get("kind") == "plan_edit"]
check("首次 plan_edit 写事件", len(first_plan_events), 1)
# 重发同一份清单
lp_g._dispatch({"tool": "plan_edit", "checklist": cl7j})
check("重发同清单触发收紧提示", lp_g.plan_note is not None
      and "advance_phase" in lp_g.plan_note, True)
unchanged = [e for e in lp_g.L if e.get("kind") == "plan_unchanged"]
check("重发同清单记 plan_unchanged 事件", len(unchanged), 1)
# 清单没变时不重复写 plan_edit 事件
check("重发同清单不重复写 plan_edit 事件",
      len([e for e in lp_g.L if e.get("kind") == "plan_edit"]), 1)
# 重发后 plan_note 要进 context（EDIT_PLAN 阶段）
check("收紧提示进 context.plan_note", "advance_phase" in (lp_g.context().get("plan_note") or ""),
      True)
# 清单变了 → 不触发收紧提示，正常重规划
lp_g._dispatch({"tool": "plan_edit", "checklist": [
    {"tool": "stretch_axis", "sids": ["C004"], "target": "净宽改法"},
    {"tool": "emit", "sids": [], "target": "落盘"},
]})
check("清单变了清除收紧提示", lp_g.plan_note, None)
check("清单变了正常写 plan_edit 事件",
      len([e for e in lp_g.L if e.get("kind") == "plan_edit"]), 2)

# 7k. emit 时清单未完成 → 软提示（不硬拦，但要 agent 看到"还差哪几项"）
#     实测 T06：做完 8/13 项就 emit，跳过 5.4 那一步 → 答案 net_width_54_m=null。
lp_h = mk_editloop()
lp_h.phase = "EDIT"
# 3 项清单：两项 edit + 一项 emit。只做第一项 edit，直接 emit → 应提示"还差 2 项"
lp_h.edit_checklist = [
    {"tool": "translate", "sids": ["C007"], "target": "右墙随动", "done": False},
    {"tool": "reopen_round", "sids": ["C006"], "target": "方窗改圆窗", "done": False},
    {"tool": "emit", "sids": [], "target": "落盘", "done": False},
]
_box3 = _Solid("C007", "wall",
               np.array([[0,0,0],[0.2,0,0],[0.2,4,0],[0,4,0],
                         [0,0,3],[0.2,0,3],[0.2,4,3],[0,4,3]], float),
               np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                         [0,4,5],[0,5,1],[1,5,6],[1,6,2],
                         [2,6,7],[2,7,3],[3,7,4],[3,4,0]], int))
lp_h.bus.scene = [_box3]
# 做完第一项 edit（translate C007）
lp_h._dispatch({"tool": "translate",
                "args": {"sids": ["C007"], "delta": [1.2, 0, 0]}, "why": "右墙随动"})
check("emit 前只完成 1/3 项", len(lp_h._edit_done), 1)
# 直接 emit（跳过第 2 项 reopen_round）→ 触发"清单未完成"提示
_out = lp_h._call("emit", {"path": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "runs", "_tmp_7k_emit.gltf")},
                  "落盘", label="emit_test")
pend_ev = [e for e in lp_h.L if e.get("kind") == "checklist_pending_at_emit"]
check("emit 未完成清单记 checklist_pending_at_emit 事件", len(pend_ev), 1)
# done 里含 emit 自己那一项（落盘成功就算做完）：1 项 edit + 1 项 emit = 2
check("提示里点明还差 1 项（done 含 emit 自己）",
      pend_ev and pend_ev[0]["payload"].get("done") == 2
      and pend_ev[0]["payload"].get("total") == 3, True)
# emit 项必须在落盘成功那一刻就打勾，否则提示会把 emit 自己算成「还没做」
check("emit 项落盘后立刻打勾", 2 in lp_h._edit_done, True)
# hint 里要写明缺哪一项（reopen_round）
_h = [s for s in lp_h.steps if s.get("hint", "").startswith("清单还差")]
check("emit 步骤 hint 指出缺 reopen_round",
      _h and "reopen_round" in _h[-1]["hint"], True)
# 清掉临时文件
try:
    os.remove(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "runs", "_tmp_7k_emit.gltf"))
except OSError:
    pass

# 7k2. 清单全部做完再落盘 → 不得再提示「还差 emit」。
#      实测 T08#1：落盘成功、返回里却写「还差 1/3 项没做：emit(sids=—)」，
#      agent 以为没写成又 emit 一次 → 两轮空转，最后 EDIT 里耗尽轮次交缺证。
lp_k2 = mk_editloop()
lp_k2.phase = "EDIT"
lp_k2.edit_checklist = [
    {"tool": "translate", "sids": ["C007"], "target": "椅子平移", "done": False},
    {"tool": "emit", "sids": [], "target": "落盘", "done": False},
]
lp_k2.bus.scene = [_box3]
lp_k2._dispatch({"tool": "translate",
                 "args": {"sids": ["C007"], "delta": [0.5, 0, 0]}, "why": "椅子平移"})
lp_k2._call("emit", {"path": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "runs", "_tmp_7k2_emit.gltf")},
            "落盘", label="emit_done")
check("清单全做完时 emit 不再报「还差 emit」",
      [e for e in lp_k2.L if e.get("kind") == "checklist_pending_at_emit"], [])
check("清单全做完时 2 项都打勾", sorted(lp_k2._edit_done), [0, 1])
try:
    os.remove(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "runs", "_tmp_7k2_emit.gltf"))
except OSError:
    pass

# 7l. emit 硬门控：清单未完成占比高时拒 emit（_dispatch 路径），最多拒 2 次后放行
lp_i = mk_editloop()
lp_i.bus.scene = [Solid("C007", "fixture", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                        np.array([[0, 1, 2]]))]
lp_i.phase = "EDIT"
lp_i.edit_checklist = [
    {"tool": "translate", "sids": ["C007"], "target": "第一步", "done": False},
    {"tool": "reopen_round", "sids": ["C006"], "target": "第二步", "done": False},
    {"tool": "stretch_axis", "sids": ["C004"], "target": "第三步", "done": False},
    {"tool": "emit", "sids": [], "target": "落盘", "done": False},
]
# 3 项工作，0 项完成 → 占比 0% < 50%，第 1 次 emit 应被拒
_emit_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_tmp_7l_emit.gltf")
lp_i._dispatch({"tool": "emit", "args": {"path": _emit_path}, "why": "落盘"})
rej1 = [e for e in lp_i.L if e.get("kind") == "emit_gate_reject"]
check("第 1 次 emit 未完成占比高被拒", len(rej1), 1)
check("拒绝时不写盘", len(lp_i.emitted), 0)
check("拒绝计数 = 1", lp_i._emit_gate_rejects, 1)
# 第 2 次仍被拒
lp_i._dispatch({"tool": "emit", "args": {"path": _emit_path}, "why": "落盘"})
check("第 2 次 emit 仍被拒", len([e for e in lp_i.L if e.get("kind") == "emit_gate_reject"]), 2)
# 第 3 次超过上限 → 放行（防死锁）
lp_i._dispatch({"tool": "emit", "args": {"path": _emit_path}, "why": "落盘"})
check("第 3 次 emit 超上限放行", len(lp_i.emitted) >= 1, True)
check("放行后仍只有 2 次拒绝", len([e for e in lp_i.L if e.get("kind") == "emit_gate_reject"]), 2)
for p_ in list(lp_i.emitted):
    try:
        os.remove(p_)
    except OSError:
        pass

# 7m. emit 门控：清单完成过半时直接放行，不拒
lp_j = mk_editloop()
lp_j.phase = "EDIT"
lp_j.edit_checklist = [
    {"tool": "translate", "sids": ["C007"], "target": "第一步", "done": False},
    {"tool": "reopen_round", "sids": ["C006"], "target": "第二步", "done": False},
    {"tool": "emit", "sids": [], "target": "落盘", "done": False},
]
lp_j._edit_done = {0}   # 2 项工作完成 1 项 = 50%，不 < 50% → 放行
_emit_path2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_tmp_7m_emit.gltf")
lp_j._dispatch({"tool": "emit", "args": {"path": _emit_path2}, "why": "落盘"})
check("清单过半完成时 emit 不拒", len([e for e in lp_j.L if e.get("kind") == "emit_gate_reject"]), 0)
for p_ in list(lp_j.emitted):
    try:
        os.remove(p_)
    except OSError:
        pass

# 7n. 方案 2：select 回传旧指纹时给提醒，纯 sid 不误报
# 真实场景加载 + 对 C004 做一次 stretch_axis，再故意回传带旧 bbox_hi 的 dict
lp_k = mk_editloop()
lp_k.phase = "EDIT"
# 不 load 赛方真实 IFC：那份模型不随仓库分发，评委环境里没有，load 会失败并把
# 下面三条 stale 断言带成假阴性。这里直接注入一块 4.8×4×0.12 的地板当 C004，
# bbox 与真实场景里的 C004 一致（lo=[4.6,-2,-.12] hi=[9.4,2,0]）。
lp_k.bus.scene = [_Solid("C004", "floor",
                         np.array([[4.6,-2,-.12],[9.4,-2,-.12],[9.4,2,-.12],[4.6,2,-.12],
                                   [4.6,-2,0.0],[9.4,-2,0.0],[9.4,2,0.0],[4.6,2,0.0]], float),
                         np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                                   [0,4,5],[0,5,1],[1,5,6],[1,6,2],
                                   [2,6,7],[2,7,3],[3,7,4],[3,4,0]], int))]
lp_k._call("stretch_axis", {"sids": ["C004"], "axis": 0, "anchor_side": "lo", "delta": 1.2},
           "加宽到 6.0（几何已改）")
# 回传旧 bbox_hi（原始 4.8 宽），应触发 stale_fingerprint
# select 不在 EDIT 白名单，_dispatch 会拦；用 _call 直接走到检测块
lp_k._call("select",
           {"items": [{"sid": "C004", "bbox_lo": [4.6, -2.0, -0.12],
                       "bbox_hi": [9.4, 2.0, 0.0], "sx": 4.8}], "where": {}},
           "复核右边界（旧指纹）")
stale_ev = [e for e in lp_k.L if e.get("kind") == "stale_fingerprint"]
check("select 回传旧 bbox_hi 触发 stale_fingerprint", len(stale_ev), 1)
_h = [s for s in lp_k.steps if s.get("hint", "").startswith("select 回传旧指纹")]
check("stale 步骤 hint 提示改用纯 sid 重查", len(_h) >= 1, True)
# 回传纯 sid（不带旧几何字段），不应触发 stale
lp_k._call("select", {"items": [{"sid": "C004"}], "where": {}},
           "用纯 sid 重查（正确做法）")
check("纯 sid 回查不再触发 stale_fingerprint", len(stale_ev), 1)

# 7p. EDIT 里读得多不算空转，同一问再问一遍才算
#     旧判据是「连续只读 ≥6 步就硬拒」，实测误杀 T10：它动手前需要 7+ 步纯读
#     （量三个插脚、配三个凹槽），第 7 步起被连拒，最后交出一串 null。
lp_r = mk_editloop()
lp_r.phase = "EDIT"
# 同上：12 个 1×1×1 立方体充当 C001..C012，够走完「连续只读」的计数判定。
lp_r.bus.scene = [
    _Solid("C%03d" % (i + 1), "part",
           np.array([[3.0 * i, 0, 0], [3.0 * i + 1, 0, 0],
                     [3.0 * i + 1, 1, 0], [3.0 * i, 1, 0],
                     [3.0 * i, 0, 1], [3.0 * i + 1, 0, 1],
                     [3.0 * i + 1, 1, 1], [3.0 * i, 1, 1]], float),
           np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                     [0,4,5],[0,5,1],[1,5,6],[1,6,2],
                     [2,6,7],[2,7,3],[3,7,4],[3,4,0]], int))
    for i in range(12)]
for _i, _sid in enumerate(["C001", "C002", "C003", "C004", "C005"]):
    lp_r._call("select", {"items": [_sid]}, "只读第 %d 步" % (_i + 1))
check("EDIT 里 5 步只读还没提醒",
      len([e for e in lp_r.L if e.get("kind") == "edit_stall_warn"]), 0)
lp_r._call("select", {"items": ["C006"]}, "只读第 6 步")
check("EDIT 里连续 6 步只读触发提醒（只是提醒）",
      len([e for e in lp_r.L if e.get("kind") == "edit_stall_warn"]), 1)
check("读得多不拦：6 步只读一次都没被拒",
      len([e for e in lp_r.L if e.get("kind") == "edit_ro_reject"]), 0)
# 换实体继续读，仍然不拦（这条正是 T10 需要的）
for _i, _sid in enumerate(["C007", "C008", "C009", "C010", "C011", "C012"]):
    lp_r._call("select", {"items": [_sid]}, "只读第 %d 步" % (_i + 7))
check("第 7~12 步仍然不拦",
      len([e for e in lp_r.L if e.get("kind") == "edit_ro_reject"]), 0)
check("第 12 步再提醒一次",
      len([e for e in lp_r.L if e.get("kind") == "edit_stall_warn"]), 2)
# 同工具 + 同参数 + 几何没变 → 返回必然一字不差，拒
for _i in range(3):
    lp_r._call("select", {"items": ["C007"]}, "同参数再问一遍 %d" % _i)
check("同参数重复调用被拒（3 次上限）",
      len([e for e in lp_r.L if e.get("kind") == "edit_ro_reject"]), 3)
check("被拒的调用确实没执行", lp_r.steps[-1].get("rejected") is True, True)
# 「不执行」不等于「不告诉它答案」：拒绝时要把上次的返回原样带上，
# 否则模型手里没数，往往换一次参数重查 —— 两轮才拿到一次的信息。
_dup = [s for s in lp_r.steps if s.get("why_rejected") == "同参数重复调用"]
check("重复被拒时仍把上次返回带上",
      bool(_dup) and "直接用即可" in (_dup[0].get("obs") or ""), True)
check("带上的确实是上次那份返回",
      bool(_dup) and "C007" in (_dup[0].get("obs") or ""), True)
lp_r._call("select", {"items": ["C007"]}, "第 4 次")
check("拒满 3 次后放行", bool(lp_r.steps[-1].get("rejected")), False)
# 一旦几何变了，同一个读数就重新合法（改完复核）
lp_r._call("translate", {"sids": ["C001"], "delta": [0.1, 0.0, 0.0]}, "真的动手改")
check("改了几何之后只读计数清零", lp_r._readonly_in_edit, 0)
_before = len([e for e in lp_r.L if e.get("kind") == "edit_ro_reject"])
lp_r._call("select", {"items": ["C007"]}, "改完再量同一处")
check("几何变了之后同一处重新可读",
      len([e for e in lp_r.L if e.get("kind") == "edit_ro_reject"]), _before)

# 7o. 点数门控：卡上列了 5 个点位，只量了 1 处就 advance → 拒（最多 2 次后放行）
_CARD_5 = ("# T\n\n## 答案字段名\n\n| 键 | 值 |\n|---|---|\n"
           "| `sphere_radius_m` | 数，球半径 |\n"
           "| `positions` | list，五个位置各一项：`{d_m, ratio_inside}` |\n\n## 约束\n\n无\n")
lp_s = Loop(Bus(ledger()), ledger(), FakePolicy(), _CARD_5, "card.md", "m.ifc",
            max_turns=60, read_only=True)
lp_s.phase = "MEASURE"
check("卡上点数解析 = 5", lp_s.card_points, 5)
# 同一个位置量三遍：参数完全相同 → 只算一处
for _i in range(3):
    _s = {"id": "m%d" % _i, "phase": "MEASURE", "tool": "sphere_region",
          "args": {"sid": "C001", "box": [0, 0, 0, 1, 1, 1]}}
    lp_s.steps.append(_s)
    lp_s.measurements.append(_s["id"])
check("同一处重复量只算 1 处", lp_s._points_short(), (1, 5))
# select 换 fields、calc 换加数都会让「参数不同」，但那不是「又量了一处」
for _i, (_t, _a) in enumerate([("select", {"items": ["C001"], "fields": ["sid", "d0"]}),
                               ("select", {"items": ["C001"], "fields": ["sid", "d1"]}),
                               ("calc", {"a": 1.0, "b": 2.0, "op": "+"}),
                               ("calc", {"a": 1.0, "b": 3.0, "op": "+"})]):
    _s = {"id": "q%d" % _i, "phase": "MEASURE", "tool": _t, "args": _a}
    lp_s.steps.append(_s)
    lp_s.measurements.append(_s["id"])
check("select/calc 不冒充「又量了一处」", lp_s._points_short(), (1, 5))
check("上下文里有「要求 5 已量 1」的提示",
      "要求 5 个点位" in (lp_s._points_note() or ""), True)
# 没量齐时不给代为推进（推出去就再也回不来）
lp_s._spin = 6
check("点位没齐时不代推", lp_s._maybe_force("x", {"obs": "{}"}, "连续 5 步无新数"), False)
check("代推被挡后仍在 MEASURE", lp_s.phase, "MEASURE")
lp_s._advance("量完了")
_pt = [e for e in lp_s.L if e.get("kind") == "advance_rejected"
       and isinstance(e["payload"].get("points"), dict)]
check("只量 1/5 就 advance 被拒", len(_pt), 1)
check("拒的时候点明 1/5", _pt and (_pt[0]["payload"]["points"]["got"],
                                   _pt[0]["payload"]["points"]["need"]), (1, 5))
check("被拒时留在 MEASURE", lp_s.phase, "MEASURE")
# 参数里裹着字符串形式的 JSON / 列表顺序不同 → 算**同**一处
_s2 = {"id": "m9", "phase": "MEASURE", "tool": "sphere_region",
       "args": {"sid": "C001", "box": "[0, 0, 0, 1, 1, 1]"}}
lp_s.steps.append(_s2)
lp_s.measurements.append("m9")
check("字符串/数组两种写法算同一处", lp_s._points_short(), (1, 5))
# 补齐到 5 处不同参数 → 放行
for _i in range(4):
    _s = {"id": "n%d" % _i, "phase": "MEASURE", "tool": "sphere_region",
          "args": {"sid": "C001", "box": [0, 0, 0, 1, 1, _i + 2]}}
    lp_s.steps.append(_s)
    lp_s.measurements.append(_s["id"])
check("补齐 5 处后不再缺", lp_s._points_short(), None)
lp_s._advance("五个位置都量了")
check("补齐后能推进", lp_s.phase, "EDIT")

# 7p. 点数门控：读不出点数就不生效（不猜）
lp_t = Loop(Bus(ledger()), ledger(), FakePolicy(), "card", "card.md", "m.ifc",
            max_turns=60, read_only=True)
lp_t.phase = "MEASURE"
check("无字段表 → 点数 0", lp_t.card_points, 0)
check("点数 0 时不拦", lp_t._points_short(), None)
# 写层的 p1_/p2_/p3_ 是「要摆到的位置」，不是「已量的点」—— 不能当 MEASURE 的配额
lp_w = Loop(Bus(ledger()), ledger(), FakePolicy(), _CARD_5, "card.md", "m.ifc",
            max_turns=60, read_only=False)
lp_w.phase = "MEASURE"
check("写层不套点位门控", lp_w._points_short(), None)

# 7q. emit 判重：同一路径 + 几何未变 → 拒；改了几何再 emit 就放行
lp_u = mk_editloop()
lp_u.phase = "EDIT"
lp_u.edit_checklist = []          # 隔离掉「清单未完成」那道门控，只看判重
lp_u.bus.scene = [_Solid("C007", "wall",
                         np.array([[0, 0, 0], [0.2, 0, 0], [0.2, 4, 0], [0, 4, 0],
                                   [0, 0, 3], [0.2, 0, 3], [0.2, 4, 3], [0, 4, 3]], float),
                         np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                                   [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                                   [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], int))]
_p_dup = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_tmp_dup.gltf")
lp_u._dispatch({"tool": "emit", "args": {"path": _p_dup}, "why": "首次落盘"})
check("首次落盘成功", len(lp_u.emitted), 1)
check("首次落盘不受判重影响", len([e for e in lp_u.L if e.get("kind") == "emit_dup_reject"]), 0)
lp_u._dispatch({"tool": "emit", "args": {"path": _p_dup}, "why": "再落一次"})
check("同路径同几何再落盘被拒",
      len([e for e in lp_u.L if e.get("kind") == "emit_dup_reject"]), 1)
# 第 2 次仍拒，第 3 次超上限放行（防死锁：上一次可能写坏了，要允许覆盖）
lp_u._dispatch({"tool": "emit", "args": {"path": _p_dup}, "why": "再落一次"})
check("第 2 次重复落盘仍被拒",
      len([e for e in lp_u.L if e.get("kind") == "emit_dup_reject"]), 2)
lp_u._dispatch({"tool": "emit", "args": {"path": _p_dup}, "why": "再落一次"})
check("第 3 次超上限放行", lp_u._emit_dup_rejects, 2)
# 改了几何之后，同一路径当然要允许覆盖
lp_u._dispatch({"tool": "translate", "args": {"sids": ["C007"], "delta": [0.3, 0, 0]},
                "why": "挪一下"})
lp_u._dispatch({"tool": "emit", "args": {"path": _p_dup}, "why": "改完再落盘"})
check("改了几何后同路径可再落盘", len(lp_u.emitted), 1)
for _p in list(lp_u.emitted):
    try:
        os.remove(_p)
    except OSError:
        pass

# 7r. MEASURE 的门槛必须是「在 MEASURE 里量过」，不能用全程累加的 measurements
#     实测 T03 两轮：进 MEASURE 时账本里早有 IDENTIFY 的测量记录，门控一进去就成立，
#     MEASURE 阶段 0 步直接 advance，之后在 VERIFY/REPORT 之间弹 5 次，交了 12 个 null。
lp_m2 = Loop(Bus(ledger()), ledger(), FakePolicy(), "card", "card.md", "m.ifc",
             max_turns=70, read_only=True)
lp_m2.phase = "MEASURE"
lp_m2.steps = [{"id": "id1", "phase": "IDENTIFY", "tool": "select",
                "args": '{"items": "C004"}', "obs": '{"n": 1}'}]
lp_m2.measurements = ["id1"]
check("IDENTIFY 留下的测量不算 MEASURE 的成绩", lp_m2._measured_in_measure(), 0)
check("MEASURE 门控不成立", lp_m2._gate_pass(), False)
lp_m2.steps.append({"id": "m1", "phase": "MEASURE", "tool": "footprint",
                    "args": '{"sid": "C004"}', "obs": '{"area": 19.2}'})
lp_m2.measurements.append("m1")
check("在 MEASURE 里量过之后门控成立", lp_m2._gate_pass(), True)

# 7s. 审计回退：缺卡面键时留在 VERIFY（那里既有全部测量工具又能 answer），
#     但驳回理由必须写明「这不是复核、是补量」—— 否则模型会原地复核再交一次同样的答案。
_CARD_KEYS = ("# T\n\n## 答案字段名\n\n| 键 | 值 |\n|---|---|\n"
              "| `net_width_m` / `net_depth_m` | 数 |\n| `floor_top_area_m2` | 数 |\n\n## 约束\n\n无\n")
lp_ck = Loop(Bus(ledger()), ledger(), FakePolicy(), _CARD_KEYS, "card.md", "m.ifc",
             max_turns=70, read_only=True)
lp_ck.phase = "VERIFY"
lp_ck.steps = [{"id": "m1", "phase": "MEASURE", "tool": "footprint",
                "args": '{"sid": "C004"}', "obs": '{"area": 19.2}'}]
lp_ck.measurements = ["m1"]
lp_ck.results["m1"] = {"area": 19.2}
lp_ck._audit("a1", {"values": {"net_width_m": 19.2}, "unknowns": [], "evidence": ["m1"]})
check("缺卡面键被拒", lp_ck.audit_rejects, 1)
check("缺键后留在 VERIFY（能补量也能交卷）", lp_ck.phase, "VERIFY")
_rej = [x for x in lp_ck.steps if x.get("id") == "audit"][-1]["obs"]
check("驳回理由写明「不是复核、是补量」", "根本没量" in _rej, True)

# 7z. DIFF 读回失败不能锁死：`_enter_diff()` 只在进 DIFF 那一刻跑一次，
#     若把 `_diff_done` 置 False，DIFF 门控就永远不成立，只能在 DIFF 里耗到预算耗尽，
#     而 `_audit` 里那段「读回失败就退回 EDIT 重新导出」永远走不到。
#     正确做法是放行并把错误留在报告里，由审计在交卷时驳回、退回 EDIT 重导。
lp_df = mk_editloop()
lp_df.phase = "DIFF"
lp_df.read_only = False
lp_df._edit_before_snap = {"C001": {"bbox_lo": [0, 0, 0], "bbox_hi": [1, 1, 1], "n_vert": 8}}
_nope = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_nope_missing.gltf")
lp_df._emitted_artifacts = {_nope: (["C001"], True)}
lp_df._enter_diff()
check("读回失败仍然放行 DIFF（不锁死）", lp_df._diff_done, True)
check("失败留在报告里", bool(lp_df._diff_report.get("errors")), True)
check("报告写明会被退回 EDIT 重导", "退回 EDIT" in (lp_df._diff_report.get("note") or ""), True)
check("DIFF 门控成立，可以往下走", lp_df._gate_pass(), True)
# 交卷时同一份 errors 会把答案驳回，并退到 EDIT
lp_df.phase = "VERIFY"
lp_df.steps.append({"id": "e1", "phase": "EDIT", "tool": "emit",
                    "args": '{"path": "x.gltf"}', "obs": '{"path": "x.gltf"}'})
lp_df.emitted.add("x.gltf")
lp_df._audit("a1", {"values": {}, "unknowns": [], "evidence": ["e1"]})
check("读回失败的答案被驳回", lp_df.audit_rejects, 1)
check("驳回后退回 EDIT 重导", lp_df.phase, "EDIT")
# 7t. reset 的代价：有「还没落盘」的改动时要先说清丢什么，别静默抹掉。
#     实测 T07#2：110 轮里 reset 了 9 次，正方体拉高做了 11 遍、球一次没切，交了 6 个 null。
#     它不是不知道要回原始态，是不知道 reset 会把它刚做完、还没 emit 的那一半一起丢掉。
def mk_resetloop():
    lp_ = mk_editloop()
    lp_.phase = "EDIT"
    lp_.edit_checklist = []            # 隔离 emit 门控，只看 reset 这道
    lp_.bus.scene = [_Solid("C001", "cube",
                            np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                                      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float),
                            np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                                      [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                                      [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], int))]
    # reset 要读 bus.pristine，测试里手动摆一份「初始快照」
    lp_.bus.pristine = [(s.sid, s.name, s.P.copy(), s.F.copy(), s.src)
                        for s in lp_.bus.scene]
    return lp_


lp_rs = mk_resetloop()
check("没动过几何时 _unemitted_changes 为空", lp_rs._unemitted_changes(), [])
lp_rs._call("stretch_axis", {"sids": ["C001"], "axis": 2,
                             "anchors": [[0, 0], [1, 2]]}, "拉高")
check("拉高后记下「未落盘的改动」", lp_rs._unemitted_changes(), [("stretch_axis", "C001")])
lp_rs._dispatch({"tool": "reset", "args": {}, "why": "想回原始态"})
check("有未落盘改动时 reset 被拒一次",
      len([e for e in lp_rs.L if e.get("kind") == "reset_reject"]), 1)
check("被拒的那一步留痕", lp_rs.steps[-1].get("rejected"), True)
_rs = lp_rs.steps[-1]["obs"]
check("说清会丢掉哪一处改动", "stretch_axis(C001)" in _rs, True)
check("说清怎么不丢（先 emit 再 reset）", "emit" in _rs and "再 reset" in _rs, True)
check("说清 reset 只回滚内存、不动已落盘文件", "已落盘的文件不受影响" in _rs, True)
# 只拒 1 次：真要丢弃重来时原样再调一遍就放行（不做硬锁）
_before_rs = len(lp_rs.L)
lp_rs._dispatch({"tool": "reset", "args": {}, "why": "确实要丢弃重来"})
check("原样再调一次就放行", bool(lp_rs.steps[-1].get("rejected")), False)
check("放行后只拒过那 1 次",
      len([e for e in lp_rs.L if e.get("kind") == "reset_reject"]), 1)
# 落盘成功之后改动就有副本了，reset 不再需要拦
lp_rs2 = mk_resetloop()
lp_rs2._call("stretch_axis", {"sids": ["C001"], "axis": 2,
                              "anchors": [[0, 0], [1, 2]]}, "拉高")
_p_r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "_tmp_reset.gltf")
lp_rs2._call("emit", {"path": _p_r, "sids": ["C001"], "fmt": "gltf"}, "先落盘")
check("落盘后未落盘改动清零", lp_rs2._unemitted_changes(), [])
lp_rs2._dispatch({"tool": "reset", "args": {}, "why": "落盘后回原始态"})
check("落盘后 reset 不再被拦",
      len([e for e in lp_rs2.L if e.get("kind") == "reset_reject"]), 0)
check("落盘后 reset 真的执行了", len(lp_rs2.bus.scene), 1)
for _p in (_p_r,):
    try:
        os.remove(_p)
    except OSError:
        pass


# 7u. emit 门控的待办顺序：改几何的项必须排在体检项前面，并单独点名。
#     实测 T07#2，门控说「还差 mesh_health(C001)、select(C001)、cut_plane(C000)、
#     mesh_health(C000)」，agent 就回去把 C001 的 mesh_health 做了 20 次，
#     真正没做的「切球」在第三位，110 轮里一次都没被执行。
lp_ord = mk_editloop()
lp_ord.phase = "EDIT"
lp_ord.edit_checklist = [
    {"tool": "mesh_health", "sids": ["C001"], "target": "体检"},
    {"tool": "select", "sids": ["C001"], "target": "读回"},
    {"tool": "cut_plane", "sids": ["C000"], "target": "切球"},
    {"tool": "mesh_health", "sids": ["C000"], "target": "体检"},
    {"tool": "emit", "sids": [], "target": "落盘"},
]
lp_ord._edit_done = {0}               # 只做完一项体检
lp_ord._dispatch({"tool": "emit", "args": {"path": "_x.gltf"}, "why": "抢交"})
_ord = [s for s in lp_ord.steps if s.get("tool") == "emit" and s.get("rejected")][-1]["obs"]
check("改几何的待办被提到最前", _ord.index("cut_plane(sids=C000)") < _ord.index("select(sids=C001)"), True)
check("单独点名「这几项是改几何的」", "改几何" in _ord, True)
check("点名到具体是哪一项", "cut_plane(sids=C000)" in _ord.split("改几何")[1], True)

print("\n%d 通过 / %d 失败" % (ok, fail))
sys.exit(1 if fail else 0)
