# -*- coding: utf-8 -*-
"""selftest.py — 不需要 LLM 的判据单测。

跑：`python selftest.py`（几秒，无网络、无模型）。

这里只测**纯逻辑**：哪些条件该判真、哪些该判假。它们是最容易"松一点就误判、
紧一点就卡死"的地方 —— 比如失败消解的判据，松了会把无关步骤当成补齐，
紧了会让一次 count_mismatch 永远挂着、整轮撞死在门控上（T09 的 89 轮就是这么来的）。
"""
import sys

sys.path.insert(0, ".")

import os  # noqa: E402
import tempfile  # noqa: E402

import tools.ops  # noqa: E402,F401  注册工具
from agent.loop import (_resolve_reason, _result_sids, _topology_text, SCOPE_LABELS,
                        Loop)  # noqa: E402
from core.runtime import Bus, Ledger  # noqa: E402

FAILED = 0


def check(group, label, got, want):
    global FAILED
    ok = got == want
    if not ok:
        FAILED += 1
    print("%s %-14s %-30s → %-14s (期望 %s)" % (
        "OK  " if ok else "FAIL", group, label, got, want))


def test_resolve():
    """失败消解的四条路径 + 两种必须拒绝的情形。"""
    # 典型失败：要 3 个门框料，只找到 2 个
    f = {"tool": "select", "want": 3, "got": 2, "sids": ["C008", "C009"], "resolved": False}
    cases = [
        ("同工具补对", f, "select", 3, 3, {"C008", "C009", "C010"}, "IDENTIFY", "same_tool"),
        ("换路径但含原结果", f, "clusters", None, 3, {"C008", "C009", "C010"}, "VERIFY", "superset"),
        ("凑够数但不含原结果", f, "clusters", None, 3, {"C004", "C005", "C017"}, "VERIFY", None),
        ("条数不够", f, "clusters", None, 2, {"C008", "C009"}, "VERIFY", None),
        ("原失败一件没找到", {"tool": "select", "want": 3, "got": 0, "sids": [],
                              "resolved": False},
         "clusters", None, 3, {"C004", "C005", "C017"}, "VERIFY", "superset"),
        ("已消解不再判", dict(f, resolved=True), "select", 3, 3, set(), "IDENTIFY", None),
        ("RECOVER 里空过", dict(f, resolved=False), "segment", None, None, set(),
         "RECOVER", "recover_move_on"),
        # 同一个工具、条数也对，但不是同一次判据 —— 仍然算同工具补对（want 一致即可）
        ("同工具 want=None", {"tool": "select", "want": None, "sids": [],
                              "resolved": False}, "select", None, None, set(), "VERIFY", None),
    ]
    for label, ff, name, want, n, sids, ph, exp in cases:
        check("消解", label, _resolve_reason(dict(ff), name, want, n, sids, ph), exp)


def test_result_sids():
    """从各种返回结构里取被指认的对象。"""
    check("取 sid", "groups 内层", _result_sids({"groups": [{"items": [{"sid": "C1"}]}]}), {"C1"})
    check("取 sid", "item 单件", _result_sids({"item": {"sid": "C3"}}), {"C3"})
    check("取 sid", "items 列表", _result_sids({"items": [{"sid": "C1"}, {"sid": "C2"}]}), {"C1", "C2"})
    check("取 sid", "非 dict 返回", _result_sids([1, 2, 3]), set())
    check("取 sid", "没有 sid 字段", _result_sids({"items": [{"x": 1}]}), set())


def _bare_loop():
    """一个不跑 LLM 的 Loop，只用来调纯逻辑方法（审计、门控）。"""
    led = Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl"))
    return Loop(Bus(led), led, policy=None, card_text="x", card_path="x",
                model_path="x", max_turns=5)


def test_audit_empty():
    """空答案必须被拒 —— 它曾经换来一个绿色的 OK（T09 54 轮后交 {}）。"""
    loop = _bare_loop()
    loop.results["num"] = {"x": 0.5}
    loop.phase = "REPORT"
    loop._audit("s9", {"values": {}, "evidence": ["num"]})
    check("审计", "空 values 被拒", loop.answer is None, True)
    check("审计", "记了一次拒绝", loop.audit_rejects, 1)

    loop2 = _bare_loop()
    loop2.results["num"] = {"x": 0.5}
    loop2.phase = "REPORT"
    loop2._audit("s9", {"values": {"d": 0.5}, "evidence": ["num"]})
    check("审计", "有内容的答案放行", bool(loop2.answer), True)


def test_audit_pointer():
    """只交 note 等于交了个指针 —— T09 用它绕过空答案检查。"""
    loop = _bare_loop()
    loop.results["x"] = {"v": 1}
    loop.phase = "REPORT"
    loop._audit("s9", {"values": {"note": "见 entities"}, "evidence": ["x"]})
    check("审计", "只有 note 被拒", loop.answer is None, True)

    loop2 = _bare_loop()
    loop2.results["x"] = {"v": 1}
    loop2.phase = "REPORT"
    loop2._audit("s9", {"values": {"has_hole": "否"}, "evidence": ["x"]})
    check("审计", "短字符串答案放行", bool(loop2.answer), True)


def test_audit_null():
    """键都在、值全是 null —— 看起来像交了答案，实际一个量都没给。"""
    for vals, want_reject in (({"box_edge_m": None, "r": None}, True),
                              ({"chair_shift_m": "未知"}, True),
                              ({"box_edge_m": 2.5}, False),
                              ({"positions": [1, 2]}, False)):
        loop = _bare_loop()
        # 证据里要有这些数，否则「数字无法追溯」会把它拒掉，测不到 null 这条规则
        loop.results["x"] = {"box_edge_m": 2.5, "positions": [1, 2], "v": 1}
        loop.phase = "REPORT"
        loop._audit("s9", {"values": dict(vals), "evidence": ["x"]})
        check("审计", "null 检测 %s" % list(vals)[0],
              loop.answer is None, want_reject)


def test_audit_precision():
    """模型照抄的是「观察里显示的 3 位小数」，审计必须按同一精度比对。

    写死 4 位时：投影给 0.523、真值 0.523074 → 判「编造」，T09 连拒三次 AUDIT_FAILED。
    """
    loop = _bare_loop()
    loop.results["wall"] = {"fill": 0.523074, "thickness": 0.2}
    loop.phase = "REPORT"
    loop._audit("s9", {"values": {"fill": 0.523}, "evidence": ["wall"]})
    check("审计", "照抄 3 位小数放行", bool(loop.answer), True)

    loop2 = _bare_loop()
    loop2.results["wall"] = {"fill": 0.523074}
    loop2.phase = "REPORT"
    loop2._audit("s9", {"values": {"fill": 0.42}, "evidence": ["wall"]})
    check("审计", "编造的数被拒", loop2.answer is None, True)


def test_scope_labels():
    """语义范围表与审计共用同一份词表，缺一个就会出现「范围外的词审计看不见」。"""
    check("词表", "四个标签", set(SCOPE_LABELS), {"门", "窗", "落地窗", "无法区分"})
    check("词表", "无重复", len(SCOPE_LABELS), len(set(SCOPE_LABELS)))


def test_ring_inside():
    """截面环的嵌套判定：必须用环上顶点，不能用质心。

    同心环（带洞板的平行截面）里，外环的质心恰好落在孔洞内 —— 改用质心判会让
    外环也变成 inner，gross=0、net area 为负（实测 C006 后墙 axis=1 返回 -21.16）。
    下面两条用旧实现必挂：outer 的质心 (0,0) 在 inner 里。
    """
    import numpy as np

    from tools.geom import ring_inside

    outer = np.array([[-2.0, -1.5], [2.0, -1.5], [2.0, 1.5], [-2.0, 1.5]])
    inner = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    check("截面", "内环在外环内", ring_inside(inner, outer), True)
    check("截面", "外环不在内环内（质心判定会错）", ring_inside(outer, inner), False)

    # 错开的两个环互不包含
    apart = np.array([[3.0, 3.0], [4.0, 3.0], [4.0, 4.0], [3.0, 4.0]])
    check("截面", "错开的两环互不包含", ring_inside(apart, outer), False)


def test_arg_sids():
    """checklist 打勾靠「这次改的实体」—— 引用解析后是 dict 列表，必须取出 sid。

    旧写法 `str(x) for x in v` 会把 {'sid': 'C017'} 原样转成字符串，跟清单里的
    "C017" 对不上，于是 T05 做完编辑清单还是 0/19、emit 被门控连拒两次。
    """
    from agent.loop import _arg_sids

    check("参数 sid", "指纹 dict 列表", _arg_sids({"sids": [{"sid": "C017"}, {"sid": "C004"}]}),
          {"C017", "C004"})
    check("参数 sid", "纯字符串列表", _arg_sids({"sids": ["C017"]}), {"C017"})
    check("参数 sid", "单个 sid 键", _arg_sids({"sid": "C006"}), {"C006"})
    check("参数 sid", "逗号串", _arg_sids({"sids": "C001, C002"}), {"C001", "C002"})
    check("参数 sid", "引用串没解析", _arg_sids({"sids": "@chair.items"}), {"@chair.items"})


def _box(sid, lo, hi):
    import numpy as np

    from tools.world import Solid

    lo, hi = np.array(lo, float), np.array(hi, float)
    P = np.array([[x, y, z] for x in (lo[0], hi[0])
                  for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    # 顶点按 (x,y,z) 的 bit 排：0=lo,1=hi
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
         (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
         (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return Solid(sid, "box", P, np.array(F, int), "test")


def _scene_bus(*solids):
    led = Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl"))
    b = Bus(led, scene=list(solids))
    b.pristine = [(S.sid, S.name, S.P.copy(), S.F.copy(), S.src) for S in b.scene]
    return b


def test_scene_primitives():
    """duplicate / reset：多副本与回滚。缺了它们，T05 的「三个独立的房间副本」没法做。"""
    import tools.edit as E  # noqa: F401  注册工具
    from core.runtime import TOOLS

    b = _scene_bus(_box("C000", [0, 0, 0], [1, 1, 1]))
    r = TOOLS["duplicate"]["fn"](b, ["C000"], 2)
    check("副本", "复制两份", r["n"], 2)
    check("副本", "场景里三件", len(b.scene), 3)
    check("副本", "编号不撞", sorted(s.sid for s in b.scene), ["C000", "C001", "C002"])
    lo, hi = b.scene[0].bbox()
    lo2, hi2 = b.scene[1].bbox()
    check("副本", "几何逐顶点相同", (lo2 - lo).tolist() + (hi2 - hi).tolist(), [0.0] * 6)
    TOOLS["translate"]["fn"](b, ["C001"], [0.5, 0, 0])
    lo3, _ = b.scene[1].bbox()
    check("副本", "改副本不影响原件", round(float(lo3[0] - lo[0]), 9), 0.5)
    rr = TOOLS["reset"]["fn"](b)
    check("回滚", "回到一件", rr["restored"], 1)
    check("回滚", "原件位置复原",
          round(float(b.scene[0].bbox()[0][0]), 9), 0.0)


def test_to_cylinder():
    """方板 → 圆盘/圆环：横截面积必须**精确**等于给定值，壳体封闭且无翻面。"""
    import math

    import tools.edit as E  # noqa: F401
    from core.runtime import TOOLS

    b = _scene_bus(_box("C000", [0, 0, 0], [1.0, 1.0, 0.1]))
    r = TOOLS["to_cylinder"]["fn"](b, "C000", area=0.64, segments=64)
    c = r["cylinder"]
    check("圆盘", "薄轴自动取 z", c["axis"], "z")
    check("圆盘", "长度不变", round(c["length"], 6), 0.1)
    check("圆盘", "体积 = 面积×长", round(r["volume_after"], 6), round(0.64 * 0.1, 6))
    check("圆盘", "封闭", r["health_after"]["closed"], True)
    check("圆盘", "无翻面", r["health_after"]["n_flipped_edges"], 0)
    # 半径按「实际采样多边形」反算，而不是 πr²：64 边形内接圆只有圆的 99.9%
    check("圆盘", "半径按采样面积反算",
          abs(c["radius"] - math.sqrt(0.64 / (0.5 * 64 * math.sin(2 * math.pi / 64)))) < 1e-9, True)

    b2 = _scene_bus(_box("C000", [0, 0, 0], [1.0, 1.0, 0.1]))
    r2 = TOOLS["to_cylinder"]["fn"](b2, "C000", area=0.64, hollow_area=0.16, segments=64)
    check("圆环", "材料体积", round(r2["volume_after"], 6), round((0.64 - 0.16) * 0.1, 6))
    check("圆环", "内径 > 0", r2["cylinder"]["inner_diameter"] > 0, True)
    check("圆环", "封闭", r2["health_after"]["watertight"], True)

    # 面积给错量级（圆比原板大 1.5 倍以上）要直接报错，不能悄悄生成一个更大的件
    b3 = _scene_bus(_box("C000", [0, 0, 0], [1.0, 1.0, 0.1]))
    try:
        TOOLS["to_cylinder"]["fn"](b3, "C000", area=4.0)
        bad = "没报错"
    except ValueError:
        bad = "报错"
    check("圆盘", "面积量级不对时拒绝", bad, "报错")


def test_card_fields():
    """卡面字段表解析：只认表格第一格的反引号标识符，正文里的编号不算字段。"""
    from agent.loop import card_field_groups

    card = ("| 键 | 值 |\n|---|---|\n"
            "| `a` / `b` | 数 |\n"
            "| `c`（含 `d` 也一样） | 数 |\n")
    check("卡面", "两行三键", card_field_groups(card), [["a", "b"], ["c", "d"]])
    check("卡面", "正文反引号不算", card_field_groups("说明：`C017` 这件是椅子"), [])
    check("卡面", "没有表", card_field_groups(""), [])


def test_audit_card_keys():
    """卡面点名的键缺了就拒 —— T04 有一轮只交三个计数也判了 OK。"""
    from agent.loop import Loop

    led = Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl"))
    card = "| 键 | 值 |\n|---|---|\n| `a` / `b` | 数 |\n"
    lp = Loop(Bus(led), led, policy=None, card_text=card, card_path="x",
              model_path="x", max_turns=8)
    lp.results["x"] = {"v": 1.0, "w": 2.0}
    lp.phase = "REPORT"
    lp._audit("s9", {"values": {"a": 1.0}, "evidence": ["x"]})
    check("卡面审计", "缺键被拒", lp.answer is None, True)
    check("卡面审计", "报出了缺哪个键",
          any("b" in p and "答案字段名" in p for p in
              [s.get("obs", "") for s in lp.steps if s.get("tool") == "answer"]), True)

    lp2 = Loop(Bus(led), led, policy=None, card_text=card, card_path="x",
               model_path="x", max_turns=8)
    lp2.results["x"] = {"v": 1.0, "w": 2.0}
    lp2.phase = "REPORT"
    lp2._audit("s9", {"values": {"a": 1.0, "b": 2.0}, "evidence": ["x"]})
    check("卡面审计", "键齐放行", bool(lp2.answer), True)

    # 确实量不出来的项，写进 unknowns 点名就不算交付不全
    lp3 = Loop(Bus(led), led, policy=None, card_text=card, card_path="x",
               model_path="x", max_turns=8)
    lp3.results["x"] = {"v": 1.0}
    lp3.phase = "REPORT"
    lp3._audit("s9", {"values": {"a": 1.0}, "evidence": ["x"],
                      "unknowns": ["b 缺：没有能给出该量的工具"]})
    check("卡面审计", "unknowns 点名后放行", bool(lp3.answer), True)


def test_arg_coerce():
    """参数写成 JSON 字符串时要接住 —— 不只是 `list`/`dict`，`float[3]`、`str[]` 也算。"""
    import tools.ops  # noqa: F401

    led = Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl"))
    bus = Bus(led)
    got = bus._coerce("sweep_translate",
                      {"moving": '["C002"]', "fixed": '["C003"]', "vector": "[0,0,-0.5]"},
                      "s1")
    check("参数还原", "float[3] 的字符串还原成数组", got["vector"], [0, 0, -0.5])
    check("参数还原", "str[] 的字符串还原成数组", got["moving"], ["C002"])
    # 本来就是数组的不动；普通字符串（路径、字段名）也不许乱 parse
    check("参数还原", "已是数组保持原样",
          bus._coerce("sweep_translate", {"vector": [0, 0, 1]}, "s1")["vector"], [0, 0, 1])
    check("参数还原", "普通字符串不动",
          bus._coerce("load", {"path": "../x/y.ifc"}, "s1")["path"], "../x/y.ifc")


def test_sweep_rotate_relative():
    """sweep_rotate 的 a0/a1 是**相对实体当前姿态**的转角，不是世界坐标刻度。

    这条契约写不清就会出现 T08 那种情况：门扇建模时已经斜着，agent 不知道该传 0..90
    还是把当前姿态当 0 再扫。实测语义是「在现有顶点上再转 deg」，所以
    「先转 +20° 再扫 -20..70」必须与「不转直接扫 0..90」命中同一段物理角度。
    """
    import numpy as np

    import tools.collide  # noqa: F401
    import tools.edit  # noqa: F401
    from tools import collide, edit
    from tools.world import Solid

    def _box(sid, x0, x1, y0, y1, z0, z1):
        P = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
        F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], int)
        return Solid(sid, "box", P, F)

    led = Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl"))
    bus = Bus(led)
    bus.scene = [_box("D", 0, 1, -0.025, 0.025, 0, 1),
                 _box("C", 0.2, 0.7, 0.5, 0.9, 0, 1)]
    base = collide.t_sweep_rotate(bus, ["D"], ["C"], [0, 0, 0], "z", 0, 90)
    edit.t_rotate_axis(bus, ["D"], [0, 0, 0], "z", 20)
    shifted = collide.t_sweep_rotate(bus, ["D"], ["C"], [0, 0, 0], "z", -20, 70)
    check("sweep_rotate", "角度相对当前姿态（先转 +20 再扫 -20..70 落在同一物理角）",
          round(shifted["first_contact_deg"] + 20, 3),
          round(base["first_contact_deg"], 3))


def test_topology():
    """拓扑层：什么时候重算、什么时候复用。

    这里用假的 compute 计数，不碰真实几何 —— 这一层要保证的是**缓存语义**
    （按代失效、按参数分键、不认墙的顺序），不是几何算得对不对。
    几何那部分由 test_orch 与 bench 覆盖。
    """
    bus = Bus(Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl")))
    calls = {"n": 0}

    def compute(b, walls, items, **params):
        calls["n"] += 1
        return ([{"wall": walls[0], "round": calls["n"]}], [], [])

    _, _, _, c1 = bus.topology.families(["W1"], ["W1"], {"tol_rel": 0.02}, compute)
    _, _, _, c2 = bus.topology.families(["W1"], ["W1"], {"tol_rel": 0.02}, compute)
    check("拓扑层", "同代同参数复用", (c1, c2, calls["n"]), (False, True, 1))

    _, _, _, c3 = bus.topology.families(["W1"], ["W1"], {"tol_rel": 0.05}, compute)
    check("拓扑层", "换参数不复用", (c3, calls["n"]), (False, 2))

    # 墙的顺序不该影响判定：族是场景的性质，不是「你按什么顺序问」的函数
    bus.topology.families(["W2", "W1"], [], {"tol_rel": 0.02}, compute)
    n_before = calls["n"]
    bus.topology.families(["W1", "W2"], [], {"tol_rel": 0.02}, compute)
    check("拓扑层", "墙序不同仍是同一份", calls["n"], n_before)

    # 改几何 -> 整代作废。这是整套缓存能成立的前提。
    bus.touch()
    _, _, _, c4 = bus.topology.families(["W1"], ["W1"], {"tol_rel": 0.02}, compute)
    check("拓扑层", "改几何后必须重算",
          (c4, calls["n"], bus.topology.stats["purges"]), (False, 4, 1))

    # 洞口缓存：同代同墙命中，换 min_area 另算一份
    def op_compute(b, sid, min_area):
        calls["n"] += 1
        return {"sid": sid, "min_area": min_area}

    bus.topology.openings("W9", op_compute, 1e-3)
    n0 = calls["n"]
    v = bus.topology.openings("W9", op_compute, 1e-3)
    check("拓扑层", "洞口同代命中", (calls["n"], v["sid"]), (n0, "W9"))
    bus.topology.openings("W9", op_compute, 0.5)
    check("拓扑层", "换 min_area 另算", calls["n"], n0 + 1)

    # parts 拆件改场景，代际必须 +1（这条以前漏了，拆完再查族会拿到拆之前的结构）
    import numpy as np

    from tools.world import Solid

    a = _box("A", [0, 0, 0], [1, 1, 1])
    b = _box("B", [3, 0, 0], [4, 1, 1])
    two = Solid("C001", "two-boxes",
                np.vstack([a.P, b.P]), np.vstack([a.F, b.F + len(a.P)]), "test")
    bus2 = _scene_bus(two)
    g0 = bus2.gen
    r = bus2.call("parts", {"sid": "C001", "keep_original": False})
    check("拓扑层", "parts 拆件后代际递增", (r["n"], bus2.gen - g0), (2, 1))
    check("拓扑层", "拆件后旧编号作废", "C001" in [s.sid for s in bus2.scene], False)


def test_topology_push():
    """推通道：改完几何要主动说出「谁跟不上了」，而不是等模型想起来回头查。

    这一条对应 T06 的真实失败：墙洞改圆了，玻璃还是方片，当轮没有任何反馈。
    """
    bus = Bus(Ledger(os.path.join(tempfile.mkdtemp(), "l.jsonl")))
    old = [{"wall": "W1",
            "opening": {"shape": "rect", "rect_fill": 1.0, "width": 1.4, "height": 1.4},
            "members": [{"sid": "G1", "rel": "fill"}, {"sid": "F1", "rel": "edge"}]}]
    new = [{"wall": "W1",
            "opening": {"shape": "round", "rect_fill": 0.785, "width": 1.58, "height": 1.57},
            "members": [{"sid": "G1", "rel": "fill"}, {"sid": "F1", "rel": "linked"}]}]
    d = bus.topology._diff(old, new)
    kinds = {x["kind"] for x in d}
    check("推通道", "洞改圆要报形状不一致", "opening_shape" in kinds, True)
    check("推通道", "关系退化要报", "member_downgraded" in kinds, True)
    txt = _topology_text(d)
    check("推通道", "文案点名到具体构件", ("G1" in txt and "F1" in txt), True)

    # 洞没变形状、关系也没变 -> 不该推（推送不能变成每步一句废话）
    quiet = bus.topology._diff(old, old)
    check("推通道", "什么都没变就不推", quiet, [])

    # 没查过族就不推：没东西可比，也不该替模型分配注意力
    bus2 = Bus(Ledger(os.path.join(tempfile.mkdtemp(), "l2.jsonl")))
    check("推通道", "没查过族不推",
          bus2.topology.after_change(lambda b, w, i, **p: ([], [], [])), None)

    # 查过族、几何变了 -> 自动对比，且只重算一次
    calls = {"n": 0}

    def compute(b, walls, items, **p):
        calls["n"] += 1
        fam = [{"wall": "W1", "opening": {"shape": "rect", "width": 1.4, "height": 1.4},
                "members": [{"sid": "G1", "rel": "fill"}]}]
        if calls["n"] > 1:          # 第二次（改完之后）洞口成了圆
            fam[0]["opening"] = {"shape": "round", "rect_fill": 0.785,
                                 "width": 1.58, "height": 1.57}
        return (fam, [], [])

    bus2.topology.families(["W1"], ["W1"], {}, compute)
    bus2.touch()
    d2 = bus2.topology.after_change(compute)
    check("推通道", "改完几何自动对比",
          (d2 is not None and d2[0]["kind"]), "opening_shape")
    check("推通道", "after_change 只重算一次", calls["n"], 2)
    check("推通道", "几何没动就不重复推",
          bus2.topology.after_change(compute), None)

    # 多视角：模型会先查后墙的窗族、再查左墙的门族，然后回头去改窗。
    # 如果只记「最后一次视角」（门），改窗时重算门族当然没差异，推送整条落空 ——
    # 实测 T06 第 2 次运行就是这样漏掉的。所以视角要按「改动落在谁身上」来挑。
    n3 = {"n": 0}
    state = {"w1": "rect"}

    def cf(b, walls, items, **p):
        n3["n"] += 1
        w = walls[0]
        shape = state["w1"] if w == "W1" else "rect"
        return ([{"wall": w,
                  "opening": {"shape": shape, "rect_fill": 0.785 if shape == "round" else 1.0,
                              "width": 1.4, "height": 1.4},
                  "members": [{"sid": "M_" + w, "rel": "fill"}]}], [], [])

    bus3 = Bus(Ledger(os.path.join(tempfile.mkdtemp(), "l3.jsonl")))
    bus3.topology.families(["W1"], [], {}, cf)      # 视角一
    bus3.topology.families(["W2"], [], {}, cf)      # 视角二（最后查的）
    state["w1"] = "round"
    bus3.touch()
    d3 = bus3.topology.after_change(cf, {"M_W1"})
    check("推通道", "改的是一号视角就推一号",
          (n3["n"], d3[0]["kind"] if d3 else None), (3, "opening_shape"))

    # 改的实体两个视角都不涉及 -> 不重算、不推（不能变成每次编辑都全量重算）
    bus3.touch()
    n_before = n3["n"]
    check("推通道", "改动不涉及查过的视角就不推",
          (bus3.topology.after_change(cf, {"OTHER"}), n3["n"]), (None, n_before))

    # 同一件事说两遍是提醒，第三遍是噪音（模型会以为自己没改，越改越偏）
    bus5 = Bus(Ledger(os.path.join(tempfile.mkdtemp(), "l5.jsonl")))
    item = [{"kind": "opening_shape", "wall": "W1", "sids": ["G1"]}]
    check("推通道", "同一件事第一遍说", len(bus5.topology._once(item) or []), 1)
    check("推通道", "第二遍还说", len(bus5.topology._once(item) or []), 1)
    check("推通道", "第三遍就闭嘴", bus5.topology._once(item), None)


if __name__ == "__main__":
    test_resolve()
    test_result_sids()
    test_audit_empty()
    test_audit_precision()
    test_audit_pointer()
    test_audit_null()
    test_scope_labels()
    test_ring_inside()
    test_arg_sids()
    test_scene_primitives()
    test_to_cylinder()
    test_card_fields()
    test_audit_card_keys()
    test_arg_coerce()
    test_sweep_rotate_relative()
    test_topology()
    test_topology_push()
    print("\n%s" % ("全部通过" if FAILED == 0 else "%d 项失败" % FAILED))
    sys.exit(1 if FAILED else 0)
