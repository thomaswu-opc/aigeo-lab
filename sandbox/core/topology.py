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
        self.stats = {"openings_hit": 0, "openings_miss": 0,
                      "families_hit": 0, "families_miss": 0, "purges": 0}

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
            return fams, loose_all, skipped, True
        self.stats["families_miss"] += 1
        fams, loose_all, skipped = compute(self.bus, walls, items, **params)
        self._fam[key] = (fams, loose_all, skipped)
        return fams, loose_all, skipped, False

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
