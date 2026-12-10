# -*- coding: utf-8 -*-
"""edit.py — 写层：改几何、体检、落盘。

与 tools/geom.py 的分工写在最前面，因为这是整个 EDIT 层唯一需要守住的纪律：

  * geom 只读，输入 Solid 输出数字；
  * edit 改变 bus.scene，并且**每次改动都返回 before/after 的可核对量**。

工具绝不返回「已完成」「成功」这类自证结论。一次编辑是否成立，只能由读回落盘文件、
用同一套只读工具重新量出来的数字来判断 —— 否则「编辑」就退化成模型自己说自己对。

坐标一律世界坐标、单位米。编辑原语不认识任何任务：translate / stretch_axis / cut_plane
可以拼出「移家具」「加宽房间」「拉高方块并切球」，但代码里没有出现这些词。
"""
import json
import math
import os
import re
import tempfile

import numpy as np

from core.runtime import tool
from tools import geom
from tools.world import Solid

WELD_TOL = 1e-7          # 顶点焊接容差（米）。房间尺度 5 m，1e-7 相当于 0.02 µm


# ================================================================ 网格原语


def _welded(P, F, tol=WELD_TOL):
    """合并重合顶点，并丢弃未被任何面引用的顶点。

    编辑链上焊接是必须的：拉伸后相邻实体的共享边上会出现只差 1e-16 的「两个顶点」，
    它们会让后续切割/封口把一条边认成两条，切口环因此断开。
    压缩同样必须：裁剪会保留原顶点表，被切掉那半边的顶点没人引用却仍在数组里，
    体积不受影响，但 V-E+F 会算成几千、落盘文件也白白变大。
    """
    P = np.asarray(P, float).reshape(-1, 3)
    F = np.asarray(F, int).reshape(-1, 3)
    if len(P) == 0 or len(F) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    key = np.round(P / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    P2 = P[first]
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[ok]
    used = np.unique(F2)
    remap = -np.ones(len(P2), int)
    remap[used] = np.arange(len(used))
    return P2[used], remap[F2]


def _plane(axis=None, value=0.0, normal=None):
    """构造平面 n·p = d。axis 写法给轴对齐平面，normal 写法给任意朝面。"""
    if normal is not None:
        n = np.asarray(normal, float)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            raise ValueError("normal 不能为零向量")
        n = n / ln
        return n, float(value)
    n = np.zeros(3)
    n[int(axis)] = 1.0
    return n, float(value)


def _clip_halfspace(P, F, n, d, side=1, eps=1e-9):
    """把三角网格裁到 n·p*side >= d*side 的半空间里（苏瑟兰-霍奇曼，逐三角形）。

    返回 (P2, F2, segs, stats)：
      segs  每条形如 ((ka, kb), pa, pb) —— 切割边，端点是平面上的插值点，
            ka/kb 是按容差量化出来的顶点键，用来把相邻三角形的切口接成环。
      stats 报三个计数：整留、整丢、被切。三者之和必须等于原三角形数，
            这是裁剪没有静默丢面的自检。
    """
    P = np.asarray(P, float).reshape(-1, 3)
    F = np.asarray(F, int).reshape(-1, 3)
    f = (P @ n - d) * side                    # >0 = 保留侧
    fs = f[F]
    keep_all = np.all(fs >= -eps, axis=1)
    drop_all = np.all(fs <= eps, axis=1)
    mix = ~(keep_all | drop_all)

    outP = [P]
    nv = len(P)
    outF = [F[keep_all]]
    segs = []
    q = 1.0 / max(eps * 1e3, WELD_TOL)

    def _key(p):
        return (int(round(p[0] * q)), int(round(p[1] * q)), int(round(p[2] * q)))

    cache = {}

    def _pt_on_edge(i, j):
        """边 i→j 与平面的交点；同一对顶点只算一次，键也一并对齐。"""
        a, b = (i, j) if i < j else (j, i)
        hit = cache.get((a, b))
        if hit is None:
            t = fs_flat[a] / (fs_flat[a] - fs_flat[b])
            p = P[a] + (P[b] - P[a]) * t
            hit = (_key(p), p)
            cache[(a, b)] = hit
        return hit

    fs_flat = f
    for t in np.nonzero(mix)[0]:
        ids = [int(F[t, 0]), int(F[t, 1]), int(F[t, 2])]
        poly = []
        cut = []
        for k in range(3):
            i, j = ids[k], ids[(k + 1) % 3]
            fi, fj = f[i], f[j]
            if fi >= -eps:
                poly.append(P[i])
                cut.append(None if abs(fi) > eps else _key(P[i]))
            if (fi > eps and fj < -eps) or (fi < -eps and fj > eps):
                kk, pp = _pt_on_edge(i, j)
                poly.append(pp)
                cut.append(kk)
        if len(poly) < 3:
            continue
        base = nv
        outP.append(np.array(poly))
        nv += len(poly)
        for m in range(1, len(poly) - 1):
            outF.append(np.array([[base, base + m, base + m + 1]]))
        # 切口线段：多边形里相邻两点都落在平面上
        m = len(cut)
        for k in range(m):
            a, b = cut[k], cut[(k + 1) % m]
            if a is not None and b is not None and a != b:
                segs.append(((a, b), poly[k], poly[(k + 1) % m]))

    P2 = np.vstack(outP) if outP else np.zeros((0, 3))
    F2 = np.vstack(outF) if outF else np.zeros((0, 3), int)
    stats = {"kept_whole": int(keep_all.sum()), "dropped_whole": int(drop_all.sum()),
             "split": int(mix.sum()), "n_in": int(len(F))}
    return P2, F2, segs, stats


def _rings(segs, eps=1e-9):
    """接环逻辑只有一份，在 geom 里；这里保留旧名，避免 cut_plane 的调用点散开。"""
    return geom.rings_from_segs(segs)


def _basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = a - n * a.dot(n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def _cut_polygons(rings, u, v):
    from shapely import Polygon

    projected = [np.column_stack((ring @ u, ring @ v)) for ring in rings]
    loops = [Polygon(coords) for coords in projected]
    parents = []
    for loop in loops:
        containers = [i for i, other in enumerate(loops)
                      if other.area > loop.area and other.contains(loop)]
        parents.append(min(containers, key=lambda i: loops[i].area) if containers else None)

    polygons = []
    for i, shell in enumerate(projected):
        depth = 0
        parent = parents[i]
        while parent is not None:
            depth += 1
            parent = parents[parent]
        if depth % 2 == 0:
            holes = [ring for j, ring in enumerate(projected) if parents[j] == i]
            polygons.append(Polygon(shell, holes))
    return polygons


def _cap(polygons, n, d, want_flip):
    from shapely import constrained_delaunay_triangles
    from shapely.geometry.polygon import orient

    u, v = _basis(n)
    tris, notes = [], []
    for poly in polygons:
        if not poly.is_valid:
            raise ValueError("Invalid cut boundary")
        for tri in constrained_delaunay_triangles(poly).geoms:
            points = np.asarray(orient(tri, sign=-1 if want_flip else 1).exterior.coords)[:3]
            tris.append(points[:, :1] * u + points[:, 1:] * v + d * n)
        notes.append({"n": len(poly.exterior.coords) - 1, "holes": len(poly.interiors),
                      "area": round(poly.area, 9), "method": "constrained_delaunay"})
    return tris, notes


def mesh_report(P, F):
    """网格体检：封闭性、边界环、重复面、退化面、朝向一致性、欧拉特征。

    这就是 Task 07 第 4 问要的那份报告，但它不针对球 —— 对任何网格都成立。
    """
    P = np.asarray(P, float).reshape(-1, 3)
    F = np.asarray(F, int).reshape(-1, 3)
    out = {"n_vert": int(len(P)), "n_tri": int(len(F))}
    if len(F) == 0:
        return dict(out, closed=False, n_boundary_edges=0, n_boundary_loops=0,
                    n_duplicate_faces=0, n_degenerate=0, euler=None,
                    signed_volume=0.0, surface_area=0.0, watertight=False,
                    bbox=None, dims=None)
    lo, hi = P.min(0), P.max(0)
    out["bbox"] = [_f(lo), _f(hi)]
    out["dims"] = [round(float(x), 9) for x in (hi - lo)]

    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(B - A, C - A)
    ar = np.linalg.norm(cr, axis=1) / 2.0
    vol = float(np.einsum("ij,ij->i", A, np.cross(B, C)).sum() / 6.0)
    # 包围盒体积与填充率。墙上有洞时填充率必然小于 1，且「少了多少」正好是洞口体积：
    # 这是判断「这面墙上有没有开口」唯一不依赖洞口实体的办法，也是 T-09 里
    # 区分「窗（墙上有贯通洞）」与「画框（墙是整的）」的那条分水岭。
    bv = float(np.prod(hi - lo))
    out["bbox_volume"] = round(bv, 9)
    out["fill"] = round(vol / bv, 9) if bv > 1e-15 else None

    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    ukey = np.sort(E, axis=1)
    uniq, cnt = np.unique(ukey, axis=0, return_counts=True)
    boundary = uniq[cnt == 1]
    nonman = uniq[cnt > 2]

    # 同向重复的有向边 = 相邻两面朝向相反（壳体没统一朝向）
    ue, ce = np.unique(E, axis=0, return_counts=True)
    flip_edges = int((ce > 1).sum())

    fkey = np.sort(F, axis=1)
    _, cf = np.unique(fkey, axis=0, return_counts=True)
    dup_faces = int((cf > 1).sum())

    # 边界环：把边界边连成环，数量就是「破洞个数」
    loops = 0
    if len(boundary):
        adj = {}
        for a, b in boundary:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
        seen = set()
        for s in adj:
            if s in seen:
                continue
            stack, comp = [s], []
            seen.add(s)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            loops += 1

    out.update({
        "closed": len(boundary) == 0,
        "watertight": len(boundary) == 0 and len(nonman) == 0 and flip_edges == 0,
        "n_boundary_edges": int(len(boundary)),
        "n_boundary_loops": loops,
        "n_nonmanifold_edges": int(len(nonman)),
        "n_duplicate_faces": dup_faces,
        "n_degenerate": int((ar < 1e-12).sum()),
        "n_flipped_edges": flip_edges,
        "euler": int(len(P) - len(uniq) + len(F)),
        "signed_volume": round(vol, 9),
        "volume": round(abs(vol), 9),
        "surface_area": round(float(ar.sum()), 9),
        "n_used_vert": int(len(np.unique(F))),
    })
    if out["n_used_vert"] != out["n_vert"]:
        out["note_unused_vert"] = "有未引用的顶点（焊接或裁剪残留）"
    return out


# ================================================================ 场景改造


def _replace(bus, S, P, F, tag=""):
    """用新几何替换场景里的同一个 sid，并清掉指纹缓存。

    为什么必须换对象实例而不是原地改 S.P：_desc 的缓存键是 (sid, id(S))，
    原地改数组 id 不变，缓存会返回改动前的指纹 —— 后续 select 就在旧数据上过滤，
    表现为「改了但判据不认」。换实例让缓存自然失效。
    """
    P, F = _welded(P, F)
    if hasattr(bus, "touch"):
        bus.touch()          # 场景代号 +1：指纹缓存按 (sid, id(S), gen) 取，避免 id 复用命中旧缓存
    new = Solid(S.sid, S.name, P, F, (S.src or "?") + ("+" + tag if tag else "+edit"))
    i = bus.scene.index(S)
    bus.scene[i] = new
    cache = getattr(bus, "_descache", None)
    if cache is not None:
        cache.clear()
    return new


def _get(bus, sid):
    for s in bus.scene:
        if s.sid == sid:
            return s
    raise KeyError(bus.missing_msg(sid))


def _flatten_sids(sids):
    """把各种形态的「实体清单」压成一维 sid 字符串列表。

    `["@leaf.items", "@chair.items"]` 这种写法解析出来是嵌套的
    （`[[{sid:"C011"}], [{sid:"C017"}]]`），逐项当 sid 处理会抛
    「场景里没有 [{'sid': ...}]」，然后被记成工具失败 —— 一个写法问题
    被误判成证据不足。这里递归展平，字符串、dict、list 三种输入都接住。
    """
    if sids is None:
        return []
    if isinstance(sids, str):
        return [x for x in sids.replace("[", " ").replace("]", " ")
                .replace(",", " ").replace("\"", " ").replace("'", " ").split() if x]
    if isinstance(sids, dict):
        if "sid" in sids:
            return [sids["sid"]]
        return _flatten_sids(sids.get("sids") or sids.get("items") or [])
    out = []
    for it in sids:
        out.extend(_flatten_sids(it))
    return out


def _sids(bus, sids):
    return [_get(bus, x) for x in _flatten_sids(sids)]


def _next_sid(bus, prefix=None):
    """场景里下一个空闲编号（沿用现有前缀，如 C020 → C021）。

    为什么不像 parts 那样用 `C017.1`：点号在引用语法 `@步骤.字段[3]` 里是分隔符，
    带点的 sid 一旦被写进引用就会解析成「C017 的第 1 个字段」，报错信息还会指向
    一个不存在的字段。顺序编号没有这个问题，也更便于 emit 之后按顺序重新编号。
    """
    mx, pref = 0, prefix
    for s in bus.scene:
        m = re.match(r"^([A-Za-z]+)(\d+)$", str(s.sid))
        if not m:
            continue
        if pref is None:
            pref = m.group(1)
        if m.group(1) == pref:
            mx = max(mx, int(m.group(2)))
    return "%s%03d" % (pref or "D", mx + 1)


def _drop_descache(bus):
    bus.touch()
    cache = getattr(bus, "_descache", None)
    if cache is not None:
        cache.clear()


def _f(v):
    return [round(float(x), 9) for x in np.asarray(v).reshape(-1)]


# ================================================================ 工具


@tool("translate",
      "把一组实体整体平移（同一个位移量、刚性、不缩放不转动）。多个实体一起给即整体移动，"
      "例如「火箭各部件作为一个整体移动」。",
      {"sids": "list 要平移的实体 sid 列表（或单个 sid）",
       "delta": "list [dx,dy,dz] 位移，米"},
      pre="实体已加载；delta 是世界坐标下的位移向量",
      degrade="若只想移动单个实体，传单元素列表；不提供绕轴转动",
      returns="{moved:[{sid,bbox_before,bbox_after}], delta, n}",
      unit="m")
def t_translate(bus, sids, delta):
    d = np.asarray(delta, float).reshape(3)
    rows = []
    for S in _sids(bus, sids):
        lo0, hi0 = S.bbox()
        S = _replace(bus, S, S.P + d, S.F, "translate")
        lo1, hi1 = S.bbox()
        rows.append({"sid": S.sid, "bbox_before": _f([lo0, hi0]), "bbox_after": _f([lo1, hi1])})
    return {"moved": rows, "n": len(rows), "delta": _f(d)}


@tool("rotate_axis",
      "把一组实体绕一条固定轴整体旋转一个角度（右手定则）。刚性变换，不缩放不剪切。"
      "转轴用「轴上一点 + 方向」给出，因此转轴不必过原点。",
      {"sids": "list 要旋转的实体 sid 列表（或单个 sid）",
       "pivot": "list [px,py,pz] 轴上的任一点，米",
       "axis": "str|list 轴向，'x'/'y'/'z' 或三分量向量",
       "angle_deg": "float 旋转角（度），右手定则：拇指指 axis 正向，四指方向为正"},
      pre="实体已加载；pivot 与 axis 共同确定一条无限长直线",
      degrade="只做刚体旋转；要绕自身中心转就把 pivot 取成该实体的包围盒中心",
      returns="{rotated:[{sid,bbox_before,bbox_after,max_shift}], pivot, axis, angle_deg}",
      unit="m / deg")
def t_rotate_axis(bus, sids, pivot, axis, angle_deg):
    piv = np.asarray(pivot, float).reshape(3)
    if isinstance(axis, str):
        m = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        if axis.lower() not in m:
            raise ValueError(f"轴只能取 x/y/z 或三分量向量，收到 {axis!r}")
        k = np.array(m[axis.lower()], float)
    else:
        k = np.asarray(axis, float).reshape(3)
    nn = float(np.linalg.norm(k))
    if nn < 1e-12:
        raise ValueError("轴向量长度为 0")
    k = k / nn
    th = math.radians(float(angle_deg))
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)
    rows = []
    for S in _sids(bus, sids):
        lo0, hi0 = S.bbox()
        P0 = np.asarray(S.P, float)
        P1 = (P0 - piv) @ R.T + piv
        shift = float(np.linalg.norm(P1 - P0, axis=1).max()) if len(P0) else 0.0
        S = _replace(bus, S, P1, S.F, "rotate")
        lo1, hi1 = S.bbox()
        rows.append({"sid": S.sid, "bbox_before": _f([lo0, hi0]), "bbox_after": _f([lo1, hi1]),
                     "max_shift": round(shift, 9)})
    return {"rotated": rows, "n": len(rows), "pivot": _f(piv),
            "axis": _f(k), "angle_deg": float(angle_deg)}


def _hole_hint(bus, S, ax, a0, b0, a1, b1):
    """这个实体在该轴上有没有洞？这次拉伸会把洞拉成多宽？保宽的 anchors 是什么？

    为什么需要：`stretch_axis` 是**顶点级重映射**，洞口顶点和其他顶点走同一条映射。
    所以「把后墙从 4.4–9.6 拉到 4.4–10.8」会把 1.4 宽的窗洞一起拉成 1.72 ——
    而 T06 要求「窗洞尺寸不变」。实测两次失败都是这个原因，模型并不知道洞被拉了。

    这里只给信息和一份可直接用的锚点，**不改任何几何行为**：
    「保洞宽」的锚点由几何推出来（洞口两端各一个锚点，洞中心随墙的映射移动），
    用不用、要不要再挪位置，仍然由调用方决定。
    """
    from core.runtime import TOOLS
    try:
        r = TOOLS["openings"]["fn"](bus, S.sid)
    except Exception:
        return None                      # 非板状 / 曲面：没有洞口可言
    if not r.get("openings"):
        return None
    axname = "xyz"[ax]
    spans = []
    for o in r["openings"]:
        rr = o.get("rect") or {}
        if r["axes"]["u"] == axname:
            spans.append(tuple(rr["u_range"]))
        elif r["axes"]["v"] == axname:
            spans.append(tuple(rr["v_range"]))
    if not spans or abs(a1 - a0) < 1e-12:
        return None
    scale = (b1 - b0) / (a1 - a0)
    if abs(scale - 1.0) < 1e-9:
        return None                      # 这个轴上没拉伸，洞不会变
    pts = [(a0, b0)]
    for h0, h1 in sorted(spans):
        c, w = (h0 + h1) / 2.0, (h1 - h0)
        c2 = b0 + (c - a0) * scale
        pts.append((h0, c2 - w / 2.0))
        pts.append((h1, c2 + w / 2.0))
    pts.append((a1, b1))
    out = []
    for f, t in pts:
        if out and f - out[-1][0] <= 1e-9:      # from 必须严格递增，端点上重合的丢掉
            continue
        out.append((-0.0 + f, -0.0 + t))
    return {"sid": S.sid,
            "holes": [{"span_before": [round(x, 4) for x in (h0, h1)],
                       "width_before": round(h1 - h0, 4),
                       "width_after": round((h1 - h0) * scale, 4)}
                      for h0, h1 in sorted(spans)],
            "scale": round(scale, 6),
            "suggest_anchors": [[round(f, 6), round(t, 6)] for f, t in out],
            "note": ("%s 在该轴上有 %d 个洞口，这个写法会把洞宽按 %.3f 倍拉伸"
                     "（%s）。洞宽要不变、洞中心随墙走，改用 suggest_anchors。"
                     % (S.sid, len(spans), scale,
                        "、".join("%.3f→%.3f" % (h1 - h0, (h1 - h0) * scale)
                                 for h0, h1 in sorted(spans))))}


@tool("stretch_axis",
      "沿某一坐标轴做分段线性重映射。两种用法择一："
      "① 给 anchors（若干 [旧坐标, 新坐标] 锚点对，锚点之间线性插值、两端按最外段斜率外推），"
      "这是「参数联动」的通用表达；"
      "② 给 anchor_side（\"lo\" 或 \"hi\"）+ delta（自由端位移），工具**按每个实体自己的包围盒**"
      "自动算区间：锚定端坐标不变，自由端 = 原坐标 + delta。"
      "用法②推荐用于「加宽/加长/加高且一端固定」：多个实体（如地板+后墙）范围不同时，"
      "锚点会按各自范围推导，避免共用 anchors 导致范围不一致的一端漂移。",
      {"sids": "list 受影响的实体 sid 列表",
       "axis": "int 0/1/2 对应 x/y/z",
       "anchors": "list [[from,to],...] 至少 2 对，按 from 升序，如 [[4.6,4.6],[9.4,11.4],[9.6,11.6]]。"
                  "与 anchor_side 二选一（给了 anchors 就按它映射，忽略 anchor_side）",
       "anchor_side": "str \"lo\" 锚定最小端（自由端=最大端 +delta）/ \"hi\" 锚定最大端（自由端=最小端 +delta）。"
                      "需与 delta 搭配",
       "delta": "number 自由端的位移（m，带符号）。lo 锚定时最大端 +delta，hi 锚定时最小端 +delta。"
                "需与 anchor_side 搭配"},
      pre="anchors 用法：严格递增且 at 两两不等；实体顶点按该轴分量落段。"
          "anchor_side 用法：lo 或 hi + delta，按每个实体自身包围盒锚定端，自由端精确 +delta",
      degrade="anchors 与 anchor_side 都缺时直接报错；anchors 少于 2 对直接报错，不做默认值猜测；"
              "anchors 段外按端点斜率外推，会拉伸到无穷远，故跨过整个实体的锚点应显式给出。"
              "anchor_side 用法无外推风险（锚定端固定、自由端精确 +delta）",
      returns="{stretched:[{sid,n_vert,max_shift,bbox_before,bbox_after,hole_hint?}], "
              "anchors:[按实体或统一], axis, mode}"
              "；实体在该轴上有洞口且会被拉伸时，多一个 hole_hint："
              "{holes:[{span_before,width_before,width_after}], scale, suggest_anchors, note}，"
              "suggest_anchors 是「洞宽不变、洞中心随墙走」的锚点，直接拿去重调即可",
      unit="m")
def t_stretch_axis(bus, sids, axis, anchors=None, anchor_side=None, delta=None):
    ax = int(axis)
    mode = "anchors" if anchors else "anchor_side"
    side = (anchor_side or "").lower()
    if anchors:
        pts = sorted(([float(a), float(b)] for a, b in anchors), key=lambda p: p[0])
        if len(pts) < 2:
            raise ValueError("anchors 至少需要 2 对 [from,to]")
        for i in range(1, len(pts)):
            if not (pts[i][0] > pts[i - 1][0] + 1e-12):
                raise ValueError("anchors 的 from 必须严格递增：%s" % [p[0] for p in pts])
        last_anchors = pts
    else:
        if side not in ("lo", "hi"):
            raise ValueError("缺 anchors 时必须给 anchor_side（lo/hi）+ delta")
        if delta is None:
            raise ValueError("缺 anchors 时必须给 anchor_side（lo/hi）+ delta")
        delta = float(delta)

    rows = []
    for S in _sids(bus, sids):
        if mode == "anchor_side":
            # 锚定端按每个实体自身包围盒取，避免多实体共用一套 anchors 导致
            # 范围不同的一端漂移（T06 地板加宽漂移的根因）。
            lo0, hi0 = S.bbox()
            a0, a1 = float(lo0[ax]), float(hi0[ax])
            if side == "lo":
                b0, b1 = a0, a1 + delta
            else:  # "hi"
                b0, b1 = a0 + delta, a1
            pts = [[a0, b0], [a1, b1]]
            last_anchors = pts
        fr = [p[0] for p in pts]
        to = [p[1] for p in pts]
        lo0, hi0 = S.bbox()
        x = S.P[:, ax].copy()
        y = np.interp(x, fr, to)          # 段外 np.interp 用端点值(平台)，不是外推
        # np.interp 在段外是常数，会把握手/贴边的顶点挤成一堆。手动补外推。
        left = x < fr[0]
        right = x > fr[-1]
        if left.any():
            k = (to[1] - to[0]) / (fr[1] - fr[0])
            y[left] = to[0] + (x[left] - fr[0]) * k
        if right.any():
            k = (to[-1] - to[-2]) / (fr[-1] - fr[-2])
            y[right] = to[-1] + (x[right] - fr[-1]) * k
        P2 = S.P.copy()
        P2[:, ax] = y
        shift = float(np.abs(y - x).max()) if len(x) else 0.0
        # 洞口的拉伸提示必须在 _replace 之前算：那之后洞里已经是新几何，
        # 「原来多宽、现在多宽」就比不出来了。
        stretched = any(abs(a - b) > 1e-12 for a, b in zip(fr, to))
        hint = (_hole_hint(bus, S, ax, float(fr[0]), float(to[0]),
                           float(fr[-1]), float(to[-1])) if stretched else None)
        S = _replace(bus, S, P2, S.F, "stretch")
        lo1, hi1 = S.bbox()
        row = {"sid": S.sid, "n_vert": int(len(S.P)), "max_shift": round(shift, 9),
               "bbox_before": _f([lo0, hi0]), "bbox_after": _f([lo1, hi1])}
        if hint:
            row["hole_hint"] = hint
        rows.append(row)
    return {"stretched": rows, "n": len(rows), "axis": "xyz"[ax], "mode": mode,
            "anchors": [[round(a, 9), round(b, 9)] for a, b in pts],
            "rule": ("anchor_side=%s delta=%.4f：按每个实体自身包围盒锚定%s端，自由端 %+.4f"
                     % (side, delta, side, delta)
                     if mode == "anchor_side"
                     else "x' = interp(x, from→to)；段外按最外段斜率外推")}


@tool("cut_plane",
      "用一个平面切开实体，保一侧，并把切口用平面面片封上（不封就是破洞）。"
      "返回切口环数量、面积、被切三角形数，以及封口前后的封闭性，便于自查。",
      {"sid": "str 被切实体",
       "axis": "int 0/1/2 平面法向沿哪根轴（与 normal 二选一）",
       "value": "float 平面位置（n·p = value 的 value），米",
       "normal": "list 可选，任意方向的平面法向 [nx,ny,nz]",
       "keep": "str 'above' 保留 n·p>=value 一侧 / 'below' 保留另一侧",
       "cap": "bool 是否封口（默认 true）"},
      pre="实体是闭合网格；平面与该实体确有相交",
      degrade="切口环不是闭合环时（有悬边）会在 dangling 里报出来，此时封口会漏，"
              "应换切割位置或先检查网格；环退化时封口退回扇形三角化并在 method 里标注",
      returns="{sid, kept_side, stats{kept_whole,dropped_whole,split,n_in}, cut{rings,area,loops},"
              " health_before, health_after, n_tri}",
      unit="m")
def t_cut_plane(bus, sid, axis=2, value=0.0, normal=None, keep="above", cap=True):
    S = _get(bus, sid)
    n, d = _plane(axis, value, normal)
    side = 1 if str(keep).lower() in ("above", ">=", "high", "upper", "1") else -1
    h0 = mesh_report(S.P, S.F)
    P2, F2, segs, stats = _clip_halfspace(S.P, S.F, n, d, side)
    rings, dangling = _rings(segs)
    u, v = _basis(n)
    polygons = _cut_polygons(rings, u, v)
    cut_area = sum(poly.area for poly in polygons)
    cap_info = None
    if cap and polygons:
        tris, notes = _cap(polygons, n, d, want_flip=(side > 0))
        if tris:
            base = len(P2)
            capP = np.vstack(tris)                                  # (n_cap_tri, 3, 3)
            F2 = np.vstack([F2, np.arange(base, base + len(capP)).reshape(-1, 3)])
            P2 = np.vstack([P2, capP.reshape(-1, 3)])
            P2, F2 = _welded(P2, F2)
        cap_info = {"loops": notes, "n_cap_tri": int(len(tris))}
    S = _replace(bus, S, P2, F2, "cut")
    h1 = mesh_report(S.P, S.F)
    return {"sid": sid, "kept_side": "above" if side > 0 else "below",
            "plane": {"normal": _f(n), "d": round(d, 9)},
            "stats": stats,
            "cut": {"n_loops": len(rings), "area": round(cut_area, 9),
                    "dangling": len(dangling), "cap": cap_info},
            "health_before": h0, "health_after": h1, "n_tri": int(len(S.F))}


@tool("mesh_health",
      "网格体检：是否封闭、破洞个数与边数、重复面、退化面、朝向一致性、欧拉特征、体积与表面积。"
      "用于检查编辑后的结果，也可对原始模型做基线。",
      {"sids": "list 要检查的实体（或单个 sid）"},
      pre="实体已加载",
      degrade="只统计三角形网格；多面片 n-gon 已在读入时三角化",
      returns="{rows:[{sid, ...}]}",
      unit="m / m² / m³")
def t_mesh_health(bus, sids):
    rows = []
    for S in _sids(bus, sids):
        r = mesh_report(S.P, S.F)
        r["sid"] = S.sid
        rows.append(r)
    return {"rows": rows, "n": len(rows)}


@tool("emit",
      "把当前场景写到磁盘，形成可再次读入的模型文件。这是编辑闭环的关键一步："
      "编辑只有落盘、再用同一个 load 读回、用只读工具重新量出的数字才算成立。",
      {"path": "str 输出路径（.gltf 或 .obj）",
       "sids": "list 可选，只写这些实体；省略则写整个场景",
       "fmt": "str 'gltf' 或 'obj'（默认按扩展名）"},
      pre="路径目录可写",
      degrade="gltf 单文件内嵌 base64 buffer，不产生外部 .bin；obj 不携带单位，"
              "读回时会走对角线先验，故默认用 gltf",
      returns="{path, format, n_solids, order[原 sid 顺序], bytes, unit}",
      unit="m")
def t_emit(bus, path, sids=None, fmt=None):
    solids = _sids(bus, sids) if sids else list(bus.scene)
    ext = os.path.splitext(path)[1].lower()
    fmt = (fmt or ext.lstrip(".") or "obj").lower()
    if fmt not in {"obj", "gltf", "glb"} or (ext and ext != "." + fmt):
        raise ValueError("Export format must match the OBJ, glTF or GLB extension")
    if not solids:
        raise ValueError("Cannot export an empty scene")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        temp_path = tmp.name
    try:
        if fmt == "obj":
            _write_obj(temp_path, solids)
            unit = None
        else:
            _write_gltf(temp_path, solids, unit="metre", binary=(fmt == "glb"))
            unit = "metre"
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return {"path": os.path.abspath(path), "format": fmt, "n_solids": len(solids),
            "order": [S.sid for S in solids], "full_scene": not sids,
            "bytes": os.path.getsize(path),
            "unit": unit,
            "note": "读回后 sid 按 order 顺序重编，前缀随格式：gltf→G000, obj→O000；"
                    "第 k 个对应 order[k]"}


# ================================================================ 落盘


def _write_obj(path, solids):
    lines, off = [], 0
    for S in solids:
        lines.append("o %s" % S.sid)
        lines.extend("v %.9f %.9f %.9f" % tuple(p) for p in S.P)
        lines.extend("f %d %d %d" % (a + 1 + off, b + 1 + off, c + 1 + off) for a, b, c in S.F)
        off += len(S.P)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# AIGeoLab sandbox · 世界坐标三角网格 · 单位 m\n")
        f.write("\n".join(lines) + "\n")


def _write_gltf(path, solids, unit="metre", binary=False):
    """写 glTF 2.0 单文件（buffer 用 base64 data URI）。

    选 glTF 而不是只写 OBJ 的原因：glTF 的规范单位是米，且允许在 asset.extras 里
    显式声明。读回时据此跳过尺度推断 —— 否则一次「加宽 1.2 m」的编辑可能因为
    对角线先验被读成毫米，闭环就假了。
    """
    import base64
    import struct

    blob = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def _add(data, atype, comp_type, target=None, minmax=False):
        nonlocal blob
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        raw = data.tobytes()
        blob.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target:
            bv["target"] = target
        views.append(bv)
        acc = {"bufferView": len(views) - 1, "componentType": comp_type,
               "count": int(data.shape[0]), "type": atype}
        if minmax:
            acc["min"] = [float(x) for x in data.min(0)]
            acc["max"] = [float(x) for x in data.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    for S in solids:
        P = np.asarray(S.P, dtype="<f4")
        # 索引必须先展平再写：accessor.count 对 SCALAR 是「元素个数」，
        # 直接传 (n_tri,3) 会让 count 写成 n_tri，只落进 1/3 的索引 ——
        # 读回来是 1/3 个壳，几何不报错、体积正好是三分之一。踩过这个坑。
        F = np.asarray(S.F, dtype="<u4").reshape(-1)
        a_pos = _add(P, "VEC3", 5126, 34962, minmax=True)
        a_idx = _add(F, "SCALAR", 5125, 34963)
        meshes.append({"name": S.sid, "primitives": [
            {"attributes": {"POSITION": a_pos}, "indices": a_idx, "mode": 4, "material": 0}]})
        nodes.append({"name": S.sid, "mesh": len(meshes) - 1})

    g = {
        "asset": {"version": "2.0", "generator": "AIGeoLab sandbox",
                  "extras": {"unit": unit, "axis": "Z-up", "frame": "world"}},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes,
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.72, 0.76, 0.80, 1.0],
                                                "metallicFactor": 0.0, "roughnessFactor": 0.85}}],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if binary:
        document = json.dumps(g).encode("utf-8")
        document += b" " * (-len(document) % 4)
        blob.extend(b"\0" * (-len(blob) % 4))
        length = 12 + 8 + len(document) + 8 + len(blob)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, length))
            f.write(struct.pack("<I4s", len(document), b"JSON"))
            f.write(document)
            f.write(struct.pack("<I4s", len(blob), b"BIN\0"))
            f.write(blob)
    else:
        g["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(g, f)


# ================================================================ 开口重建


def _ring_angles(seg, w, h, cu=0.0, cv=0.0):
    """环带采样的角度序列：按矩形四角把一周分成四段，段内均匀、端点恰为角点。

    纯等角度会把四个角斜切掉（角点不在序列里），而切掉的角是实打实的体积 ——
    实测 6.4×3 的板因此少算 0.041 m³。角点角度必须**从圆心看**，不能用板中心：
    圆心偏移 0.1 m 时两者不同，用错就切错角。
    """
    if seg % 4:
        seg = max(4, (seg // 4) * 4)
    per = max(2, seg // 4)
    cw = np.array([[w, h], [-w, h], [-w, -h], [w, -h]], float)
    corners = np.sort(np.mod(np.arctan2(cw[:, 1] - cv, cw[:, 0] - cu), 2 * np.pi))
    angs = []
    for i in range(4):
        a0 = float(corners[i])
        a1 = float(corners[(i + 1) % 4]) + (2 * np.pi if i == 3 else 0.0)
        for m in range(per):
            angs.append(a0 + (a1 - a0) * m / per)
    return np.array(angs), per * 4


def _unit_poly_area(angs):
    """单位角度序列围成的多边形面积（r=1）。用来把目标面积精确换回半径。"""
    p = np.stack([np.cos(angs), np.sin(angs)], 1)
    q = np.roll(p, -1, axis=0)
    return 0.5 * abs(float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])))


def _ray_to_rect(cu, cv, dx, dy, w, h):
    """从圆心 (cu,cv) 沿方向 (dx,dy) 射到矩形边界（±w, ±h）的距离。

    这里必须从**圆心**出发求交点。用 w/|dx| 这种「从板中心出发」的写法，
    圆心一偏移，外点就会整体平移——实测整块墙被搬走 0.1 m，z 从 0..3 变成 0.1..3.1。
    """
    ts = []
    if abs(dx) > 1e-12:
        for bx in (w, -w):
            t = (bx - cu) / dx
            if t > 0:
                ts.append(t)
    if abs(dy) > 1e-12:
        for by in (h, -h):
            t = (by - cv) / dy
            if t > 0:
                ts.append(t)
    return min(ts) if ts else 0.0


def _disc_ring_tris(angs, r, w, h, cu=0.0, cv=0.0):
    """把「矩形外框 − 同心圆」这一个环带三角化：相邻两条射线的内外点围成四边形。"""
    inner, outer = [], []
    for a in angs:
        d = np.array([np.cos(a), np.sin(a)])
        t = _ray_to_rect(cu, cv, d[0], d[1], w, h)
        inner.append(np.array([cu, cv]) + d * r)
        outer.append(np.array([cu, cv]) + d * t)
    n = len(inner)
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.append((inner[i], outer[i], outer[j]))
        tris.append((inner[i], outer[j], inner[j]))
    return np.array(inner), np.array(outer), tris


def _tri_area_2d(a, b, c):
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


@tool("reopen_round",
      "把板上的洞口改成圆形（同面积），并把板、孔壁整体重建为闭合网格。"
      "用于「方窗改圆窗」：不挪动几何、不缩放板，只重建开口。",
      {"sid": "str 带洞口的板（轴对齐，单一厚度方向）",
       "center": "list [x,y,z] 新洞口的中心（只取板平面内的两个分量）",
       "area": "float 目标开口面积 m²（圆半径由它反算）",
       "segments": "int 圆的边数（默认 48，越大越接近理想圆）"},
      pre="板是轴对齐的六面体，且只有一个洞口；圆必须完全落在板面内",
      degrade="圆超出板面时直接报错，不做裁剪 —— 静默裁剪会得到一个看起来对、"
              "但开口面积不对的结果；非轴对齐的板不适用，应先用 stretch/布尔路径",
      returns="{sid, opening{area, diameter, center}, health_before, health_after, n_tri}",
      unit="m / m²")
def t_reopen_round(bus, sid, center, area, segments=48):
    S = _get(bus, sid)
    lo, hi = S.bbox()
    d = hi - lo
    k = int(np.argmin(d))
    rest = [i for i in range(3) if i != k]
    ku, kv = rest
    # center：兼容 [x,y,z] 和 [x,z]（BIM 常见用法——agent 在 x-z 截面量得洞口中心）。
    # 2D 时缺的那一维（板法向 k）取板中心，这样 agent 不必自己算板法向。
    c = np.asarray(center, float)
    if c.size == 2:
        c3 = np.zeros(3)
        c3[0] = c[0]; c3[2] = c[1]
        c3[1] = (lo[1] + hi[1]) / 2       # 缺 y（板法向常见是 y）
        c = c3
    else:
        c = c.reshape(3)
    half_w = float(d[ku]) / 2.0
    half_h = float(d[kv]) / 2.0
    cu = float(c[ku] - (lo[ku] + hi[ku]) / 2.0)     # 圆心相对板中心的偏移
    cv = float(c[kv] - (lo[kv] + hi[kv]) / 2.0)
    # 半径由「实际采样点的单位多边形面积」反算，而不是 πr² 或正 n 边形公式。
    # 题目约束的是开口面积；用 r=sqrt(A/π) 时内接多边形只有 A 的 99.7%，
    # 而这 0.3% 恰好是本题要报的数，不能靠「近似」糊过去。
    angs, seg0 = _ring_angles(max(8, int(segments)), half_w, half_h, cu, cv)
    r = math.sqrt(float(area) / _unit_poly_area(angs))

    # 圆必须整个落在板面内，且离板边留出余量，否则环带三角化会自交
    if abs(cu) + r > half_w - 1e-6 or abs(cv) + r > half_h - 1e-6:
        raise ValueError("圆超出板面（或贴边）：圆心偏移 (%.4f, %.4f)，半径 %.4f，板半宽 %.4f/%.4f"
                         % (cu, cv, r, half_w, half_h))

    seg = seg0
    inner, outer, ring = _disc_ring_tris(angs, r, half_w, half_h, cu, cv)
    ring = [t for t in ring if _tri_area_2d(*t) > 1e-12]

    k0, k1 = float(lo[k]), float(hi[k])
    P, F = [], []
    # 两层顶点：先把内圆与环带外点各放两组（k0 / k1），再补矩形四角
    def add(pt2, kk):
        # inner/outer 已经是「以板中心为原点、含圆心偏移」的坐标，这里只补板中心
        p = np.zeros(3)
        p[ku] = pt2[0] + (lo[ku] + hi[ku]) / 2
        p[kv] = pt2[1] + (lo[kv] + hi[kv]) / 2
        p[k] = kk
        P.append(p)
        return len(P) - 1

    # 环带外点已落在矩形边界上，无需再补角点
    idx = {}
    for kk, tag in ((k0, "a"), (k1, "b")):
        for i in range(seg):
            idx[(tag, "in", i)] = add(inner[i], kk)
            idx[(tag, "out", i)] = add(outer[i], kk)

    def tri(i, j, l):
        F.append((i, j, l))

    # 两个大面：k1 侧朝 +k，k0 侧朝 -k
    for i in range(seg):
        j = (i + 1) % seg
        tri(idx[("b", "in", i)], idx[("b", "out", i)], idx[("b", "out", j)])
        tri(idx[("b", "in", i)], idx[("b", "out", j)], idx[("b", "in", j)])
        tri(idx[("a", "in", i)], idx[("a", "out", j)], idx[("a", "out", i)])
        tri(idx[("a", "in", i)], idx[("a", "in", j)], idx[("a", "out", j)])
    # 孔壁：朝圆心
    for i in range(seg):
        j = (i + 1) % seg
        tri(idx[("a", "in", i)], idx[("b", "in", i)], idx[("b", "in", j)])
        tri(idx[("a", "in", i)], idx[("b", "in", j)], idx[("a", "in", j)])
    # 侧面：沿矩形四条边，把相邻外点按 k 方向连成带（共线三角形会被面积过滤掉）
    for i in range(seg):
        j = (i + 1) % seg
        quad = (idx[("a", "out", i)], idx[("a", "out", j)],
                idx[("b", "out", j)], idx[("b", "out", i)])
        tri(quad[0], quad[1], quad[2])
        tri(quad[0], quad[2], quad[3])

    P = np.array(P, float)
    F = np.array(F, int)
    # 朝向自检：重建后的壳体可能因构造时的缠绕顺序而整体法向朝内
    # （signed_volume < 0 → fill 为负）。这会让 agent 的 mesh_health 误判
    # 「重建失败」——工具明明返回 ok:true，产出却是无效网格（静默失效）。
    # 统一按「有符号体积为正」翻面，保证壳体外法向朝外。
    A0, B0, C0 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    vol = float(np.einsum("ij,ij->i", A0, np.cross(B0, C0)).sum() / 6.0)
    if vol < 0:
        F = F[:, ::-1].copy()
    h0 = mesh_report(S.P, S.F)
    S = _replace(bus, S, P, F, "reopen")
    # 侧面会产生大量共线退化三角形（直边上多点共线），保留会让「退化面」计数失真。
    keep = []
    A, B, C = S.P[S.F[:, 0]], S.P[S.F[:, 1]], S.P[S.F[:, 2]]
    ar = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2.0
    keep = S.F[ar > 1e-12]
    if len(keep) != len(S.F):
        S = _replace(bus, S, S.P, keep, "reopen_clean")
    h1 = mesh_report(S.P, S.F)
    return {"sid": sid,
            "opening": {"area": round(float(area), 9),
                        "diameter": round(2 * r * math.cos(math.pi / seg), 9),
                        "circumscribed_diameter": round(2 * r, 9),
                        "center": [round(float(c[0]), 9), round(float(c[1]), 9), round(float(c[2]), 9)],
                        "radius": round(r, 9), "segments": seg,
                        "axis_in_plane": ["xyz"[ku], "xyz"[kv]], "axis_thin": "xyz"[k]},
            "plate": {"bbox": [_f(lo), _f(hi)], "size": [round(float(x), 9) for x in d]},
            "health_before": h0, "health_after": h1, "n_tri": int(len(S.F))}


# ================================================================ 场景级原语
# duplicate / reset 不是「改几何」，是「改场景」：前者让同一份几何出现多份副本，
# 后者把场景整体退回读入那一刻。任务卡里出现「用三个独立的房间副本」「在副本上验证」
# 这类要求时，缺了它们，agent 只能把同一份模型挪来挪去 —— 挪到第二个位置时，
# 第一个位置的证据已经被自己毁掉了，于是只能交「尚未在副本上平移」。
# 两者都不认识任何任务：谁都可以复制，谁都可以回滚。


@tool("duplicate",
      "把一组实体整体复制成新的独立实体：几何深拷贝、位置不变、原实体保留。"
      "返回每个原编号对应的新编号。用于「同一份模型需要多份副本、每份各自改动」。",
      {"sids": "list 要复制的实体 sid 列表（或单个 sid）",
       "n": "int 复制几份（默认 1，上限 8）"},
      pre="实体已加载；n ≥ 1",
      degrade="复制只做刚体拷贝（不改位置、不改形状）；要复制后各自平移，复制完再用 translate 分别移动",
      returns="{copies:[{copy, map{原sid:新sid}, sids[], bbox}], n, n_new, new_sids[], "
              "map{n=1 时}, next_sid}",
      unit="m")
def t_duplicate(bus, sids, n=1):
    src = _sids(bus, sids)
    if not src:
        raise ValueError("sids 为空：要复制哪些实体？传 sid 列表或 @步骤.items 引用")
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 1
    n = max(1, min(n, 8))
    lo0 = np.min([S.bbox()[0] for S in src], axis=0)
    hi0 = np.max([S.bbox()[1] for S in src], axis=0)
    copies = []
    for c in range(n):
        mp = {}
        for S in src:
            sid_new = _next_sid(bus)
            sub = Solid(sid_new, "%s#copy%d" % (S.name or S.sid, c + 1),
                        S.P.copy(), S.F.copy(), (S.src or "?") + "+dup")
            bus.scene.append(sub)
            mp[S.sid] = sid_new
        sub_solids = [s for s in bus.scene if s.sid in set(mp.values())]
        lo = np.min([s.bbox()[0] for s in sub_solids], axis=0)
        hi = np.max([s.bbox()[1] for s in sub_solids], axis=0)
        copies.append({"copy": c + 1, "map": mp, "sids": list(mp.values()),
                       "bbox": [_f(lo), _f(hi)]})
    _drop_descache(bus)
    # 新编号必须放在**观察层不会裁剪的位置**：copies 是「清单里的 dict」，观察层按实体
    # 字段白名单（sid/dims/cx/cy…）过滤，map / sids 会被整条丢掉 —— 实测 T05 的 agent
    # 看到 {"copies":[{"bbox":…}]}，据此断言「duplicate 没有生成副本，场景里没有 C025」，
    # 于是整题报缺证。所以这里额外在**顶层**给 map（dict）与 new_sids（字符串列表），
    # 两者都不在裁剪路径上。
    flat = [sid for c in copies for sid in c["sids"]]
    out = {"copies": copies, "n": len(copies), "n_new": len(flat),
           "new_sids": flat, "next_sid": _next_sid(bus),
           "source_bbox": [_f(lo0), _f(hi0)],
           "note": "副本几何与原实体逐顶点相同；后续对副本的任何编辑都不影响原实体。"
                   "新编号见 new_sids（按 copies 顺序排列）；下一份副本会从 next_sid 继续编号。"}
    if len(copies) == 1:
        out["map"] = copies[0]["map"]          # {原 sid: 新 sid}，n=1 时直接给映射
    return out


@tool("reset",
      "把整个场景恢复到 load 时的初始状态：撤销本次运行里所有编辑与复制，sid 与几何都回到读入那一刻。"
      "用于「同一份原始模型上试多套改法」——不必重新 load 就能回到干净状态。",
      {},
      pre="本次运行已经 load 过（有初始快照）",
      degrade="只回滚内存场景，已 emit 到磁盘的文件不受影响（它们是当时的证据，不该被抹掉）",
      returns="{restored, sids[], note}",
      unit="m")
def t_reset(bus):
    pr = getattr(bus, "pristine", None)
    if not pr:
        raise ValueError("没有初始快照：本次运行还没 load 过模型，无从回滚")
    bus.scene = [Solid(sid, name, P.copy(), F.copy(), src) for sid, name, P, F, src in pr]
    _drop_descache(bus)
    return {"restored": len(bus.scene), "sids": [s.sid for s in bus.scene],
            "note": "场景已回到 load 时的状态：此前的编辑与 duplicate 出的副本都已撤销，"
                    "编号与几何与初始一致。已落盘的文件不受影响。"}


def _cyl_ring_mesh(seg, r_out, r_in, k, k0, k1, cu, cv, ku, kv):
    """沿 k 轴、轴线过 (cu,cv) 的圆柱（r_in=0）或圆环网格。

    顶点按 (u, v, k) 三个世界轴分量摆放；整体朝向由调用方按有符号体积统一翻面，
    所以这里只管拓扑闭合，不必操心 (ku,kv,k) 是不是右手序。
    """
    seg = max(8, int(seg))
    angs = np.arange(seg, dtype=float) * (2.0 * np.pi / seg)
    cos, sin = np.cos(angs), np.sin(angs)
    P, F = [], []

    def pt(r, i, kk):
        p = np.zeros(3)
        p[ku] = cu + r * cos[i]
        p[kv] = cv + r * sin[i]
        p[k] = kk
        return p

    ao = [len(P) + i for i in range(seg)]
    P.extend(pt(r_out, i, k0) for i in range(seg))
    bo = [len(P) + i for i in range(seg)]
    P.extend(pt(r_out, i, k1) for i in range(seg))
    for i in range(seg):
        j = (i + 1) % seg
        # 外壁朝外：t × k 指向轴外（t 是逆时针切向）
        F.append((ao[i], ao[j], bo[j]))
        F.append((ao[i], bo[j], bo[i]))
    if r_in > 1e-9:
        ai = [len(P) + i for i in range(seg)]
        P.extend(pt(r_in, i, k0) for i in range(seg))
        bi = [len(P) + i for i in range(seg)]
        P.extend(pt(r_in, i, k1) for i in range(seg))
        for i in range(seg):
            j = (i + 1) % seg
            F.append((ai[i], bi[i], bi[j]))      # 内壁朝轴心（法向与外壁相反）
            F.append((ai[i], bi[j], ai[j]))
            F.append((bi[i], bo[i], bo[j]))      # k1 端面环带，法向 +k
            F.append((bi[i], bo[j], bi[j]))
            F.append((ai[i], ai[j], ao[j]))      # k0 端面环带，法向 -k
            F.append((ai[i], ao[j], ao[i]))
    else:
        # r=0 时 pt() 本身就落在轴线上（cu,cv），不需要单独算圆心
        ca = len(P)
        P.append(pt(0.0, 0, k0))
        cb = len(P)
        P.append(pt(0.0, 0, k1))
        for i in range(seg):
            j = (i + 1) % seg
            F.append((cb, bo[i], bo[j]))         # k1 端面扇，法向 +k
            F.append((ca, ao[j], ao[i]))         # k0 端面扇，法向 -k
    return np.array(P, float), np.array(F, int)


@tool("to_cylinder",
      "把一个轴对齐的板/块整体换成同轴圆柱（圆盘），或给 hollow_area 时换成圆环："
      "横截面积由 area 给定（半径由它反算，不靠近似），沿该轴的长度与轴向位置不变。"
      "用于「方玻璃改圆玻璃」「方窗框改圆窗框」「方形洞口盒改圆柱洞口」。",
      {"sid": "str 目标实体（轴对齐的板/块）",
       "area": "float 目标横截面积 m²（实心圆盘就是截面面积；圆环是外圆面积）",
       "hollow_area": "float 可选，内圆孔面积 m²；给了就是圆环（窗框），不给就是实心",
       "axis": "int 可选 圆柱轴 0/1/2；省略时取该实体包围盒最薄的那根轴",
       "center": "list 可选 [x,y,z]，轴线通过的平面位置（只取横截面两轴，轴向位置仍由实体包围盒定）",
       "segments": "int 圆的边数（默认 64，越大越接近理想圆）"},
      pre="实体是轴对齐的板/块；hollow_area 必须小于 area",
      degrade="只做「整件换成圆柱/圆环」，不保留原件的非圆轮廓细节；需要保留则应改用 cut_plane 系列",
      returns="{sid, cylinder{axis, length, radius, diameter, area, hollow_radius, inner_diameter}, "
              "volume_before, health_after, n_tri}",
      unit="m / m² / m³")
def t_to_cylinder(bus, sid, area, hollow_area=None, axis=None, center=None, segments=64):
    S = _get(bus, sid)
    lo, hi = S.bbox()
    d = hi - lo
    if isinstance(axis, str) and axis.strip().lower() in ("x", "y", "z"):
        axis = "xyz".index(axis.strip().lower())
    k = int(axis) if axis is not None else int(np.argmin(d))
    if k not in (0, 1, 2):
        raise ValueError("axis 只能是 0/1/2，收到 %r" % (axis,))
    rest = [i for i in range(3) if i != k]
    ku, kv = rest
    area = float(area)
    if area <= 0:
        raise ValueError("area 必须为正（横截面积 m²）")
    h0 = mesh_report(S.P, S.F)

    c = np.array([(lo[i] + hi[i]) / 2.0 for i in range(3)])
    if center is not None:
        if isinstance(center, str):
            # 模型常把坐标写成 "[7.0, 2.1, 1.6]" 这样的字符串
            center = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", center)]
        cc = np.asarray(center, float).reshape(-1)
        if cc.size >= 3:
            c[ku], c[kv] = cc[ku], cc[kv]
        elif cc.size == 2:
            c[ku], c[kv] = cc[0], cc[1]
        else:
            raise ValueError("center 需要 2 或 3 个数，收到 %r" % (center,))

    seg = max(8, int(segments))
    angs = np.arange(seg, dtype=float) * (2.0 * np.pi / seg)   # 均匀角
    unit_area = _unit_poly_area(angs)
    r_out = math.sqrt(area / unit_area)
    r_in = 0.0
    if hollow_area is not None:
        ha = float(hollow_area)
        if ha <= 0:
            raise ValueError("hollow_area 必须为正，或不传")
        if ha >= area - 1e-9:
            raise ValueError("hollow_area(%.6g) 必须小于 area(%.6g)" % (ha, area))
        r_in = math.sqrt(ha / unit_area)

    # 外圆允许略微超出原截面轮廓：等面积的圆一定「比正方形宽」（边中点外面多一点、
    # 四个角上少一点），把方玻璃改圆玻璃本来就该这样，拦掉等于这个工具干不了正事。
    # 但超出太多（>1.5 倍半宽）说明面积给错了量级，那不是「改圆」而是「换了个更大的件」。
    half_u = d[ku] / 2.0
    half_v = d[kv] / 2.0
    grow = r_out / max(1e-9, min(half_u, half_v))
    if grow > 1.5:
        raise ValueError(
            "外圆半径 %.4f 是原实体截面半宽 %.4f/%.4f 的 %.2f 倍 —— 面积 %.4f m² 与此件不匹配。"
            "等面积的圆本来就比正方形宽（最多 √(4/π)≈1.13 倍半宽），但 1.5 倍以上说明面积给错了；"
            "先量原件的实际尺寸，再按它的截面面积给 area。"
            % (r_out, half_u, half_v, grow, area))

    k0, k1 = float(lo[k]), float(hi[k])
    P, F = _cyl_ring_mesh(seg, r_out, r_in, k, k0, k1,
                          float(c[ku]), float(c[kv]), ku, kv)
    P, F = _welded(P, F)
    # 与 reopen_round 同一条朝向自检：壳体的有符号体积必须为正，否则外法向朝内，
    # 后续 collide / mesh_health 会把一件实心件当成「反向壳」。
    A0, B0, C0 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    vol = float(np.einsum("ij,ij->i", A0, np.cross(B0, C0)).sum() / 6.0)
    if vol < 0:
        F = F[:, ::-1].copy()
    S = _replace(bus, S, P, F, "to_cylinder")
    h1 = mesh_report(S.P, S.F)
    vol_after = abs(float(h1.get("signed_volume") or 0.0))
    return {"sid": sid,
            "cylinder": {"axis": "xyz"[k], "length": round(float(k1 - k0), 9),
                         "center": [round(float(x), 9) for x in c],
                         "axis_span": [round(k0, 9), round(k1, 9)],
                         "radius": round(r_out, 9), "diameter": round(2 * r_out, 9),
                         "area": round(area, 9),
                         "hollow_radius": round(r_in, 9) if r_in else 0.0,
                         "inner_diameter": round(2 * r_in, 9) if r_in else 0.0,
                         "hollow_area": round(float(hollow_area), 9) if hollow_area else 0.0,
                         "segments": seg},
            "expanded": bool(grow > 1.0 + 1e-9),
            "growth_ratio": round(float(grow), 4),
            "volume_before": round(abs(float(h0.get("signed_volume") or 0.0)), 9),
            "volume_after": round(vol_after, 9),
            "health_after": h1, "n_tri": int(len(S.F))}


# ================================================================ 圆盘 / 圆环工具结束
