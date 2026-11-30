# -*- coding: utf-8 -*-
"""topology.py — 场景拓扑状态（洞口、族、成员归属）。

这是「状态」，不是「工具」。
    拓扑是场景自身的属性，不是模型要主动查的东西。做成工具，模型就得记住「什么时候该查」：
    查早了浪费一轮，查晚了漏改（T06 改完洞口没回头查玻璃，玻璃还是方的）。
    做成状态则是：算一次、按代失效、谁来读都一样。

失效方式：按 `bus.gen` **整代清空**。
    `gen` 是「几何被改过」的唯一计数 —— load / 任何 _replace / duplicate / parts / reset
    都会 +1。不把 gen 塞进缓存键，是因为那样每个代际都攒一份，长跑会累积内存；
    而拓扑的有效期本来就只到「下一次几何改动」为止。整代清空更贴合语义，
    也让「缓存里会不会有过期值」这个问题从根上消失 —— 过期值不可能存在，它已被清掉。

刻意不做的事：
    * 不新增工具、不新增阶段。模型永远不需要为了「维护拓扑」调用任何东西。
    * 不缓存**测量答案**（distance / angle / clearance 之类）。那些是某一时刻的答案，
      换个问法就该重算，缓存它们会让模型拿着已经不存在的几何去写答案 —— 那是
      「看起来完全合规的编造」，比胡说一个数字更糟。这里只缓存场景的**结构**
      （洞口在哪、谁挂在洞口上），结构是几何的纯函数，几何一变就是另一份结构。
"""
import json


class Topology:
    """场景拓扑。挂在 Bus 上，惰性创建（见 runtime.Bus.topology）。

    compute 回调由调用方传入，本模块不 import 任何 tools —— 它只管「记住」，
    怎么算仍然归 tools/brep.py（洞口）与 tools/family.py（族）。
    这样拓扑层可以独立测试，也不会和工具注册表形成循环依赖。
    """

    def __init__(self, bus):
        self.bus = bus
        self._gen = getattr(bus, "gen", 0)
        self._open = {}     # (sid, min_area) -> openings 结果
        self._fam = {}      # (walls, params) -> (families, loose, skipped)
        # 历史视角（跨代保留）：key -> {walls, items, params, fams, gen}。
        # 为什么要多个而不是「最后一次」：实测 T06 第 2 次运行，模型先查了后墙 C006 的族、
        # 又查了左墙 C005 的门族，然后去改 C006 —— 而「最后一次」是 C005，重算它当然没差异，
        # 推送整条落空。视角必须按「改动落在谁身上」来挑，不能按「谁最后被问」。
        self._views = {}
        # 每句话说过几次。同一件事反复说会摧毁提示的价值：实测 T06 有一轮，模型
        # 平移窗户（正是响应上一句提醒）之后，族关系还没到位，于是又被**一模一样**的
        # 一句话说了一遍 —— 它接着又移了一次，越移越偏。说两遍是提醒，说三遍是噪音。
        self._said = {}
        self.stats = {"openings_hit": 0, "openings_miss": 0,
                      "families_hit": 0, "families_miss": 0, "purges": 0,
                      "after_change": 0, "after_change_ms": 0.0,
                      "views_recomputed": 0, "suppressed": 0}

    # ------------------------------------------------------------ 代际

    def _sync(self):
        """几何被改过就整代作废。调用点全部在「读之前」，所以读到的必然是当代结构。"""
        g = getattr(self.bus, "gen", 0)
        if g != self._gen:
            self._gen = g
            self._open.clear()
            self._fam.clear()
            self.stats["purges"] += 1

    def gen(self):
        return self._gen

    # ------------------------------------------------------------ 洞口

    def openings(self, sid, compute, min_area=1e-3):
        """一面板状构件上的面内缺料。同一代内重复问，直接给上次那份。

        洞口只依赖这面墙自己的顶点，与场景里其他实体无关 —— 缓存它不存在
        「零件变了但墙没变」这类跨实体失效问题，代际一到就清，安全。
        """
        self._sync()
        key = (sid, round(float(min_area), 9))
        hit = self._open.get(key)
        if hit is not None:
            self.stats["openings_hit"] += 1
            return hit
        self.stats["openings_miss"] += 1
        val = compute(self.bus, sid, min_area)
        self._open[key] = val
        return val

    # ------------------------------------------------------------ 族

    def families(self, walls, items, params, compute):
        """洞口与挂在它上面的构件。返回 (families, loose, skipped, from_cache)。

        `items` **不进缓存键**，这是刻意保持的既有语义（见 family.t_assembly 的说明）：
        族由洞口和接触决定，items 只影响 loose 清单。所以命中时用本次的 items
        重新过滤 loose，族本身直接复用。

        参数键按「名字排序后取六位小数」生成，不硬编码参数名 —— 以后给 assembly
        加参数，这里不用改。
        """
        self._sync()
        key = (tuple(sorted(str(w) for w in walls)),
               tuple((k, round(float(v), 6)) for k, v in sorted(params.items())))
        hit = self._fam.get(key)
        if hit is not None:
            self.stats["families_hit"] += 1
            fams, loose_all, skipped = hit
            self._remember(key, walls, items, params, fams)
            return fams, loose_all, skipped, True
        self.stats["families_miss"] += 1
        fams, loose_all, skipped = compute(self.bus, walls, items, **params)
        self._fam[key] = (fams, loose_all, skipped)
        self._remember(key, walls, items, params, fams)
        return fams, loose_all, skipped, False

    def _remember(self, key, walls, items, params, fams):
        """记下这次查询的视角（含当时的族与代际），供改完之后对比。

        只留最近 8 个：模型会拿不同 items / walls 反复问，无限留着没意义。
        同一个 key 再问时先摘掉再插回，保证淘汰的是「最久没问过」的那个。
        """
        self._views.pop(key, None)
        self._views[key] = {"walls": list(walls), "items": list(items),
                            "params": dict(params), "fams": fams, "gen": self._gen}
        while len(self._views) > 8:
            self._views.pop(next(iter(self._views)))

    # ------------------------------------------------------------ 改完之后

    def after_change(self, compute, changed=None):
        """几何刚被改过：挑出「改动落在谁身上」的那些视角，重算并对比。

        `changed` 是本次被改的 sid 集合（编排层从已解析的参数里取）。挑视角的规则是
        **改动有没有碰它**：改了 C006，就重算「洞口在 C006」「成员里有 C006」的视角；
        改的是 C005 就不去重算 C006 的族 —— 那既浪费，也会让推送变噪。

        `changed=None`（取不到 sid）时退化成「所有过期视角都重算」：宁可多算，
        也不能因为取不到参数就把提醒整个丢掉。

        返回 [] / None 表示没什么要说的。这是**推送**，不是门控 —— 不拦任何动作。
        """
        import time
        if not self._views:
            return None
        cur = getattr(self.bus, "gen", 0)
        pending = [(k, v) for k, v in list(self._views.items())
                   if v["gen"] != cur and self._touches(v, changed)]
        if not pending:
            return None
        t0 = time.perf_counter()
        out = []
        for _k, v in pending:
            old_fams = v["fams"]
            # 重算走 families()，它会 _remember 把该视角更新到当代，
            # 所以同一个视角不会被反复重算；旧族在重算前已经取出来了。
            new_fams, _loose, _sk, _c = self.families(
                v["walls"], v["items"], v["params"], compute)
            self.stats["views_recomputed"] += 1
            out.extend(self._diff(old_fams, new_fams))
        self.stats["after_change"] += 1
        self.stats["after_change_ms"] = round(
            self.stats["after_change_ms"] + (time.perf_counter() - t0) * 1000, 1)
        return self._once(out)

    def _once(self, diff, limit=2):
        """同一件事最多说 limit 次。

        为什么会重复：模型按提示改了、但没改到位，下一轮族关系依然是那样，于是同一句话
        又被推一遍。它看到「还是 C014 没填满洞口」会以为自己没改，然后改第二次、第三次 ——
        越改越偏。说两遍足够（一遍提醒、一遍确认它确实没生效），第三遍起闭嘴。
        """
        if not diff:
            return None
        kept = []
        for d in diff:
            sig = (d.get("kind"), d.get("wall"), tuple(d.get("sids") or []))
            n = self._said.get(sig, 0)
            if n >= limit:
                self.stats["suppressed"] += 1
                continue
            self._said[sig] = n + 1
            kept.append(d)
        return kept or None

    @staticmethod
    def _touches(view, changed):
        """这次改动有没有碰到这个视角（它的墙，或它族里的成员）。"""
        if not changed:
            return True
        ch = set(changed)
        if ch & set(view["walls"]):
            return True
        for f in view["fams"]:
            for m in (f.get("members") or []):
                if m.get("sid") in ch:
                    return True
        return False

    def _diff(self, old_fams, new_fams):
        """只报「改完之后对不上」的，不报「本来就不完美」的。

        族按 (wall, 同墙内序号) 配对：同一面墙的洞口按面积降序排，序号在改前改后
        通常稳定；洞口数量变了才可能错位，那种情况下宁可少报也不乱报。
        """
        rank = {"fill": 3, "edge": 2, "linked": 1, "void": 0}
        out = []
        old_by_wall, new_by_wall = {}, {}
        for f in old_fams:
            old_by_wall.setdefault(f["wall"], []).append(f)
        for f in new_fams:
            new_by_wall.setdefault(f["wall"], []).append(f)

        for wall, ofs in old_by_wall.items():
            nfs = new_by_wall.get(wall) or []
            for i, of in enumerate(ofs):
                if i >= len(nfs):
                    continue
                nf = nfs[i]
                oo = of.get("opening") or {}
                no = nf.get("opening") or {}
                om = {m["sid"]: m for m in (of.get("members") or [])}
                nm = {m["sid"]: m for m in (nf.get("members") or [])}

                # 1) 洞口换了形状（方 -> 圆）：族里还按矩形建的件要不要跟着改。
                #    这是 T06 那一族的根因 —— 墙改圆了，玻璃还是方片，而没有任何东西
                #    在那一轮告诉模型「你漏了一件」。
                if (oo.get("shape") != no.get("shape")
                        and no.get("shape") not in (None, "rect")):
                    fills = sorted(s for s, m in nm.items()
                                   if m.get("rel") in ("fill", "edge"))
                    if fills:
                        out.append({"kind": "opening_shape", "wall": wall,
                                    "was": oo.get("shape"), "now": no.get("shape"),
                                    "rect_fill": no.get("rect_fill"),
                                    "width": no.get("width"), "height": no.get("height"),
                                    "sids": fills})

                # 2) 原先贴着洞口的件，改完不再贴着（从成员里消失）
                lost = sorted(s for s, m in om.items()
                              if m.get("rel") in ("fill", "edge") and s not in nm)
                if lost:
                    out.append({"kind": "member_lost", "wall": wall, "sids": lost})

                # 3) 关系退化：fill -> edge/linked（还在，但不再填满洞口）
                down = sorted(s for s, m in om.items()
                              if m.get("rel") in ("fill", "edge") and s in nm
                              and nm[s].get("rel") != "void"
                              and rank.get(nm[s].get("rel"), 0) < rank.get(m["rel"], 0))
                if down:
                    out.append({"kind": "member_downgraded", "wall": wall, "sids": down,
                                "detail": {s: {"was": om[s].get("rel"),
                                               "now": nm[s].get("rel")} for s in down}})
        return out

    # ------------------------------------------------------------ 观测

    def report(self):
        """命中情况。用来回答「拓扑层到底省没省」——没有这个数字，重构就是凭感觉。"""
        s = dict(self.stats)
        op = s["openings_hit"] + s["openings_miss"]
        fam = s["families_hit"] + s["families_miss"]
        s["openings_total"] = op
        s["families_total"] = fam
        s["openings_hit_rate"] = round(s["openings_hit"] / op, 3) if op else None
        s["families_hit_rate"] = round(s["families_hit"] / fam, 3) if fam else None
        s["gen"] = self._gen
        return s

    def dump(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.report(), f, ensure_ascii=False, indent=2)
