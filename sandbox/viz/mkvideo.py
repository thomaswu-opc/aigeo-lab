# -*- coding: utf-8 -*-
"""把提交材料里的**真实素材**合成一支 5 分钟内演示片（含中文旁白与字幕）。

素材只有三类，全部来自仓库：
  1. 三维快照     docs/demo/snap_room.png / snap_t07.png / snap_t06.png（viz/snap3d.py 出图）
  2. 前端证据     docs/demo/screenshot.png（观测台真实截图）+ 真实代码/真实运行产物
  3. 数字         全部从 runs/*.md、runs/bench_*/result.json 里抄，不手写

用法：
    python viz/mkvideo.py                 # 出片到 ../docs/demo/demo.mp4
    python viz/mkvideo.py --slides-only   # 只出静帧（调版式用）

依赖：Pillow、ffmpeg（PATH 里）、edge-tts（pip install edge-tts，第一次要联网合成旁白）。
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SAND = os.path.dirname(HERE)
REPO = os.path.dirname(SAND)
DEMO = os.path.join(REPO, "docs", "demo")
WORK = os.path.join(REPO, "docs", "video")
OUT = os.path.join(DEMO, "demo.mp4")

W, H = 1920, 1080
FPS = 30

# ── 配色：和观测台同一套暗色系 ────────────────────────────────────────────
BG = "#0b0e13"
PANEL = "#141a22"
PANEL2 = "#1a222c"
LINE = "#2a3542"
TXT = "#e9eff7"
MUT = "#93a3b4"
ACC = "#e8763a"
TEAL = "#48b8a6"
RED = "#e5534b"
CODEBG = "#0f1620"

F_BOLD = "C:/Windows/Fonts/msyhbd.ttc"
F_REG = "C:/Windows/Fonts/msyh.ttc"
F_MONO = "C:/Windows/Fonts/consola.ttf"

_cache = {}


def font(path, size):
    k = (path, size)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(path, size)
    return _cache[k]


def b(size):
    return font(F_BOLD, size)


def r(size):
    return font(F_REG, size)


def m(size):
    return font(F_MONO, size)


def mz(size):
    """带中文的「等宽」标签：Consolas 缺 CJK 字形，混排会画成方框，一律退回雅黑。"""
    return font(F_REG, size)


def runs_of(s, size):
    """逐字分配字体：ASCII 用等宽，其余用雅黑。返回 [(字, 字体)]。"""
    monof, cjk = font(F_MONO, size), font(F_REG, size)
    return [(ch, monof if ord(ch) < 128 else cjk) for ch in s]


def mixed(d, xy, s, size, fill, anchor_left=True):
    rr = runs_of(s, size)
    w = sum(f.getlength(c) for c, f in rr)
    x = xy[0] - (w if anchor_left == "r" else 0)
    for c, f in rr:
        d.text((x, xy[1]), c, font=f, fill=fill)
        x += f.getlength(c)
    return w


# ── 基础绘制 ──────────────────────────────────────────────────────────────
def new_slide():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # 顶部一点点冷光，避免整张死平
    glow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(glow).ellipse((-500, -700, 1400, 500), fill=46)
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    im = Image.composite(Image.new("RGB", (W, H), "#16202c"), im, glow)
    d = ImageDraw.Draw(im)
    return im, d


def wrap(text, fnt, max_w):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if fnt.getlength(cur + ch) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def text(d, xy, s, fnt, fill=TXT, max_w=None, lh=1.45, anchor=None):
    if max_w is None:
        d.text(xy, s, font=fnt, fill=fill, anchor=anchor)
        return xy[1] + fnt.size * lh
    y = xy[1]
    for ln in wrap(s, fnt, max_w):
        d.text((xy[0], y), ln, font=fnt, fill=fill)
        y += int(fnt.size * lh)
    return y


def panel(d, box, fill=PANEL, outline=LINE, radius=14, width=1):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def paste_round(im, src, box, radius=12, shadow=True):
    """把图贴进 box（等比裁切填满），带圆角与投影。"""
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    sw, sh = src.size
    k = max(bw / sw, bh / sh)
    nw, nh = int(sw * k + 0.5), int(sh * k + 0.5)
    im2 = src.resize((nw, nh), Image.LANCZOS)
    im2 = im2.crop(((nw - bw) // 2, (nh - bh) // 2, (nw - bw) // 2 + bw, (nh - bh) // 2 + bh))
    mask = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw, bh), radius=radius, fill=255)
    if shadow:
        sh_img = Image.new("RGBA", (bw + 60, bh + 60), (0, 0, 0, 0))
        ImageDraw.Draw(sh_img).rounded_rectangle((30, 30, bw + 30, bh + 30), radius=radius,
                                                 fill=(0, 0, 0, 150))
        sh_img = sh_img.filter(ImageFilter.GaussianBlur(18))
        im.paste(Image.new("RGB", sh_img.size, "#000000"), (x0 - 30, y0 - 30), sh_img.split()[3])
    im.paste(im2, (x0, y0), mask)


TOK = re.compile(r'(#[^\n]*|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\b\d+(?:\.\d+)?\b|'
                 r'\b(?:def|class|return|if|not|and|or|in|for|while|None|True|False|import|from|self)\b)')


def code_block(im, d, box, lines, size=23, title=None, hl=(), pad=22, gutter=True):
    x0, y0, x1, y1 = box
    panel(d, box, fill=CODEBG, outline=LINE, radius=12)
    y = y0 + pad
    if title:
        d.text((x0 + pad, y), title, font=mz(size - 4), fill=MUT)
        y += int(size * 1.9)
    for i, raw in enumerate(lines):
        is_hl = i in set(hl)
        if is_hl:
            d.rounded_rectangle((x0 + 8, y - 5, x1 - 8, y + int(size * 1.62)), radius=8,
                                fill="#241a14")
            d.rectangle((x0 + 8, y - 5, x0 + 12, y + int(size * 1.62)), fill=ACC)
        tx = x0 + pad
        if gutter:
            d.text((tx, y), "%2d" % (i + 1), font=mz(size - 4), fill="#3c4855")
            tx += int(size * 2.0)
        col_default = "#ffd9c2" if is_hl else TXT

        def emit(seg, col):
            nonlocal tx
            if not seg:
                return
            rr = runs_of(seg, size)
            for ch, f in rr:
                d.text((tx, y), ch, font=f, fill=col)
                tx += f.getlength(ch)

        pos = 0
        for mo in TOK.finditer(raw):
            emit(raw[pos:mo.start()], col_default)
            tok = mo.group(0)
            c = col_default
            if tok.startswith("#"):
                c = "#6b7c8c"
            elif tok[0] in "\"'":
                c = "#9fd6a8"
            elif tok[0].isdigit():
                c = "#e8b86a"
            elif tok[0].isalpha():
                c = "#7fb2e6"
            emit(tok, c)
            pos = mo.end()
        emit(raw[pos:], col_default)
        y += int(size * 1.62)
    return y


# ── 页眉 / 页脚 ───────────────────────────────────────────────────────────
def chrome(im, d, idx, label, n):
    d.text((88, 46), "几何实验场", font=b(26), fill=TXT)
    d.text((88 + b(26).getlength("几何实验场") + 14, 50), "HACK26 · AI 几何", font=mz(20), fill=MUT)
    tag = "%02d / %02d   %s" % (idx + 1, n, label)
    d.text((W - 88 - mz(20).getlength(tag), 50), tag, font=mz(20), fill=MUT)
    d.line((88, 96, W - 88, 96), fill=LINE, width=1)
    # 进度条
    d.rectangle((0, H - 5, W, H), fill="#161d26")
    d.rectangle((0, H - 5, int(W * (idx + 1) / n), H), fill=ACC)


def caption(d, s, y=968):
    fnt = r(31)
    lines = wrap(s, fnt, W - 176)
    if len(lines) > 2:
        lines = lines[:2]
    yy = y - (len(lines) - 1) * 20
    for ln in lines:
        d.text((88, yy), ln, font=fnt, fill="#cfdae7")
        yy += 46


# ── 各镜 ──────────────────────────────────────────────────────────────────
def s_title(d, im, t):
    src = Image.open(os.path.join(DEMO, "snap_room.png")).convert("RGB")
    cover = src.resize((W, int(W * src.size[1] / src.size[0])), Image.LANCZOS)
    if cover.size[1] < H:
        cover = src.resize((int(H * src.size[0] / src.size[1]), H), Image.LANCZOS)
    x = (cover.size[0] - W) // 2
    y = (cover.size[1] - H) // 2
    im.paste(cover.crop((x, y, x + W, y + H)), (0, 0))
    veil = Image.new("L", (W, H), 0)
    vd = ImageDraw.Draw(veil)
    for i in range(W):
        vd.line((i, 0, i, H), fill=int(150 + 105 * (i / W)))
    im.paste(Image.new("RGB", (W, H), "#080b10"), (0, 0), veil)
    d = ImageDraw.Draw(im)
    d.text((120, 330), "几何理解沙盒", font=b(104), fill=TXT)
    d.text((124, 470), "GEOMETRY  SANDBOX  /  HACK26", font=mz(26), fill=ACC)
    d.line((124, 530, 640, 530), fill=LINE, width=2)
    for i, s in enumerate(["名称不可信", "靠几何认", "每个数有出处", "改完必须读回"]):
        d.text((124 + i * 300, 570), s, font=r(30), fill="#b9c8d8")
    d.text((124, 800), "输入：一个模型文件 + 一段自然语言要求", font=r(28), fill=MUT)
    d.text((124, 848), "输出：有据可查的答案，或一份改完并读回的模型", font=r(28), fill=MUT)
    d.text((W - 124 - m(24).getlength("2026-11-29"), 848), "2026-11-29", font=mz(24), fill=MUT)


def s_problem(d, im, snap):
    d.text((88, 140), "问题", font=mz(24), fill=ACC)
    text(d, (88, 180), "文件里的「名字」一个都不能用", b(52), TXT, max_w=760)
    text(d, (88, 268), "同一份文件里塞着好几组互不相连的模型；门可能叫 Wall，"
                       "椅子可能叫 Furniture，IFC 类型也可能反着写。",
         r(27), "#b9c8d8", max_w=740, lh=1.6)
    card = (88, 420, 828, 900)
    panel(d, card, fill=CODEBG)
    d.text((112, 444), "sandbox/tasks/T08.md", font=mz(21), fill=MUT)
    lines = [
        "本卡是智能体在本次运行中收到的全部任务信息。",
        "卡内不含任何角度答案、",
        "不含对象编号、",
        "不含解题步骤。",
        "",
        "格式未知、单位未知、朝向未知、",
        "对象编号与名称不可信。",
    ]
    y = 490
    for i, ln in enumerate(lines):
        hl = i in (1, 2, 3, 6)
        if hl:
            d.rectangle((100, y - 6, 106, y + 36), fill=ACC)
        d.text((124, y), ln, font=r(25), fill="#ffd9c2" if hl else "#a9bccd")
        y += 46
    d.text((112, 812), "→ 答案只能来自形状与位置", font=b(24), fill=TEAL)
    paste_round(im, snap, (900, 300, 1832, 830), radius=14)
    d.text((900, 846), "AI_Geometry_Input.ifc · 房间簇 12 个实体", font=mz(21), fill=MUT)
    d.text((900, 880), "橙色＝门扇（摆在墙外，还是斜的）   绿色＝椅子", font=mz(21), fill="#c9b6a8")
    caption(d, "名称、类别、IFC 类型全不可信——所以每一个判断，只能来自形状和位置。")


def s_layers(d, im, t):
    d.text((88, 140), "方法", font=mz(24), fill=ACC)
    text(d, (88, 178), "三层：编排 / 工具 / 审计", b(52), TXT)
    rows = [
        ("编排层", "8 个阶段，每阶段只放该阶段的工具",
         ["PHASE_TOOLS 越界调用直接拒；RECOVER 负责退回上一步",
          "点数门控 · emit 判重 · 空转硬拒 · 收口窗口"], TEAL),
        ("工具层", "43 个算子，没有一个带题目编号",
         ["41 个几何算子 + answer / emit；全部是无状态的纯函数",
          "同一套算子解 12 道题，换题不改代码"], ACC),
        ("审计层", "答案里每个数字必须出现过",
         ["数字要在某次工具返回里真实出现；追溯不到 = 编的",
          "写层还要求 emit 落盘并读回，否则拒收"], "#7fb2e6"),
    ]
    y = 280
    for name, head, subs, col in rows:
        panel(d, (88, y, 1832, y + 168))
        d.rectangle((88, y + 18, 92, y + 150), fill=col)
        d.text((124, y + 26), name, font=b(34), fill=col)
        d.text((124, y + 82), head, font=r(28), fill=TXT)
        for i, s in enumerate(subs):
            d.text((700, y + 34 + i * 46), s, font=r(24), fill=MUT)
        y += 190
    code_block(im, d, (88, 862, 1832, 962),
               ['"MEASURE": {"select", "pick", "rank", "distance", "calc", "profile", ...}   # 越界 → gate blocked'],
               size=22, gutter=False)
    caption(d, "越界就拒；每个数字要能在某次工具返回里找到，找不到就是编的。")


def s_oneshot(d, im, t):
    d.text((88, 140), "一条命令", font=mz(24), fill=ACC)
    text(d, (88, 178), "reproduce.sh 跑完整个证据链", b(52), TXT)
    box = (88, 280, 1240, 900)
    panel(d, box, fill=CODEBG)
    d.rounded_rectangle((88, 280, 1240, 330), radius=12, fill="#182029")
    for i, c in enumerate(("#e5534b", "#e8b86a", "#48b8a6")):
        d.ellipse((110 + i * 26, 297, 124 + i * 26, 311), fill=c)
    d.text((210, 294), "sandbox — bash", font=mz(19), fill=MUT)
    lines = [
        ("$ bash reproduce.sh", TXT),
        ("  == 1. 造变体 ==            4 个：OBJ 转换 / 名随机 / 单位 mm / 绕竖轴 45°·90°", MUT),
        ("  == 2. agent 自行求解 ==    IFC 原件 · 出录像 + 账本", MUT),
        ("  == 3. 对照组 ==            同一套工具，外部 plan 驱动 → 逐位一致", MUT),
        ("  == 4. 重跑 + 对抗样本 ==   gate = GATE_BLOCKED · fab = AUDIT_FAILED", MUT),
        ("  == 5. 降级路径 ==          无 key、无记录也跑得通", MUT),
        ("  == 6. 读层四题 + 写层五题 ==  再跑独立验收", MUT),
        ("  == 7. 观测页导出 ==        单文件 HTML，双击即看", MUT),
        ("", TXT),
        ("$ python verify_edits.py     # 只读磁盘产物，用另一套算法重算", TXT),
        ("  90 项检查，通过 89，不通过 0，已知限制 1", TEAL),
        ("", TXT),
        ("$ python bench.py --reps 3   # 12 用例 × 3 次，看方差", TXT),
        ("  36 次 22 通过 · 61%        → runs/bench.md §1.8", MUT),
    ]
    y = 356
    for s_, c in lines:
        d.text((120, y), s_, font=mz(22), fill=c)
        y += 40
    x = 1290
    tiles = [("4/4", "变体答案一致", "偏差 < 1e-6 m", TEAL),
             ("0", "对照组与 agent 的差", "同一条 plan", ACC),
             ("22/36", "12 用例 × 3 次", "通过率 61%", "#7fb2e6")]
    for i, (big, lab, sub, col) in enumerate(tiles):
        panel(d, (x, 300 + i * 196, 1832, 470 + i * 196))
        d.text((x + 40, 330 + i * 196), big, font=b(56), fill=col)
        d.text((x + 40, 402 + i * 196), lab, font=r(24), fill=TXT)
        d.text((x + 40, 436 + i * 196), sub, font=mz(19), fill=MUT)
    caption(d, "同一张卡只换格式、单位、朝向：距离不变，偏差小于 1e-6 米。")


def s_replay(im, d, shot):
    d.text((88, 92), "过程可回看", font=mz(23), fill=ACC)
    d.text((88, 122), "每一步为什么这么调，都在账本里", font=b(44), fill=TXT)
    legend = [("1", "8 个阶段，越界就拒"), ("2", "命中几条＝唯一性"), ("3", "这一步真正拿到的几何")]
    x = 88
    for num, lab in legend:
        d.ellipse((x, 186, x + 26, 212), fill=ACC)
        d.text((x + 8, 187), num, font=b(17), fill="#150c06")
        d.text((x + 34, 184), lab, font=r(23), fill=MUT)
        x += 34 + r(23).getlength(lab) + 46

    # 截图原尺寸 1500×940，这里取上半区（去掉底部「账本/导入」），几乎 1:1 铺满，字才看得清
    top = shot.crop((0, 0, shot.size[0], 620))
    aw, ah = 1744, 648
    k = min(aw / top.size[0], ah / top.size[1])
    w, h = int(top.size[0] * k), int(top.size[1] * k)
    ix0, iy0 = 88 + (aw - w) // 2, 220
    panel(d, (ix0 - 6, iy0 - 6, ix0 + w + 6, iy0 + h + 6), fill="#0f1620", outline=LINE)
    im.paste(top.resize((w, h), Image.LANCZOS), (ix0, iy0))

    # 用细框圈出三处，比实心圆点更不挡字
    boxes = [((330, 62, 1066, 86), (1078, 74), "1"),
             ((396, 238, 456, 262), (466, 232), "2"),
             ((1118, 70, 1492, 296), (1502, 304), "3")]
    for (bx0, by0, bx1, by1), (nx, ny), num in boxes:
        d.rectangle((ix0 + bx0 * k, iy0 + by0 * k, ix0 + bx1 * k, iy0 + by1 * k),
                    outline=ACC, width=3)
        cx, cy = ix0 + nx * k, iy0 + ny * k
        d.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill=ACC)
        d.text((cx - 5, cy - 15), num, font=b(18), fill="#150c06")

    caption(d, "不是放录像：右边这幅图，就是这一步 agent 真实拿到的几何。")


def s_audit(im, d):
    d.text((88, 140), "可追溯", font=mz(24), fill=ACC)
    text(d, (88, 178), "每个数字都要点得回去", b(52), TXT)
    code_block(im, d, (88, 268, 1030, 752), [
        'def _audit(self, sid, ans):',
        '    """答案里的每个数字必须能在某个',
        '       证据步骤的输出里找到。找不到 = 编的。"""',
        '    ev = self._norm_evidence(ans.get("evidence"))',
        '',
        '    if not self.read_only and self._edit_before_snap \\',
        '            and not self.emitted:',
        '        # 写层：改了但没落盘 → 退回 EDIT',
        '        return self._reject("未 emit 落盘")',
        '',
        '    missing = self._numbers_not_in_pool(ans)',
        '    if missing:',
        '        # 只认工具返回过的数',
        '        return self._reject(missing)',
    ], size=19, hl=(1, 2, 12, 13))
    box = (1060, 268, 1832, 752)
    panel(d, box, fill="#1a1214", outline="#4a2a28")
    d.text((1090, 296), "一次真实的拒绝（bench_T06_1 · AUDIT_FAILED）", font=mz(20), fill="#e5928a")
    d.line((1090, 334, 1802, 334), fill="#3d2622", width=1)
    txt = ("这些数字无法追溯到任何证据步骤：[6.0, 8.2]\n"
           "—— 用 calc 把派生量算一遍再提交；\n"
           "审计只认工具返回过的数，你在脑子里算的减法不算证据。")
    y = 356
    for ln in txt.split("\n"):
        y = text(d, (1090, y), ln, r(25), "#f0c9c3", max_w=700, lh=1.6) + 6
    d.text((1090, 560), "同一条规矩：", font=b(23), fill=MUT)
    for i, s in enumerate(["批量 rank 给一个数", "单条 distance 复核同一个数", "两条路径一致，才允许提交"]):
        d.text((1090, 604 + i * 44), "→ " + s, font=r(24), fill="#cfdae7")
    # 证据链：一行四个箭头，说明「数字从哪来、谁在核」
    chain = ["工具返回", "证据池 results[id]", "审计逐数比对", "交卷 / 拒收"]
    x = 88
    for i, step in enumerate(chain):
        w = mz(24).getlength(step) + 52
        panel(d, (x, 790, x + w, 852), fill=PANEL2 if i < 3 else "#241a14",
              outline=LINE if i < 3 else ACC)
        d.text((x + 26, 806), step, fill=MUT if i < 3 else "#ffd9c2", font=mz(24))
        x += w
        if i < 3:
            d.text((x + 14, 804), "→", fill=ACC, font=b(26))
            x += 56
    caption(d, "追溯不到就点名；两条路径给出同一个数，才允许交卷。")


def s_write(im, d, t07, t06):
    d.text((88, 132), "写层", font=mz(24), fill=ACC)
    text(d, (88, 170), "改完必须落盘、必须读回", b(48), TXT)
    paste_round(im, t07, (88, 250, 940, 700), radius=12)
    d.text((88, 716), "T07 · 抬高 + 球切顶（布尔）", font=b(26), fill=TXT)
    d.text((88, 754), "3/3 通过 · 尺寸 2.5×2.5×3.0 · 球冠 h=1.5 封闭", font=mz(20), fill=TEAL)
    paste_round(im, t06, (980, 250, 1832, 700), radius=12)
    d.text((980, 716), "T06 · 后墙开圆洞 + 净宽收窄到 5.4 m", font=b(26), fill=TXT)
    d.text((980, 754), "1/3 通过 · 墙已改圆（ntri=384）· 窗框与玻璃还是方的", font=mz(20), fill=RED)
    d.rounded_rectangle((1600, 250, 1832, 300), radius=10, fill="#2a1512", outline=RED, width=2)
    d.text((1618, 262), "未完成项 ③", font=b(24), fill="#ff9c92")
    code_block(im, d, (88, 800, 1832, 896),
               ["同一串编辑动作，只换输入：3 组 OK（偏差 ≤ 8e-8），绕竖轴 90° 一组 AUDIT_FAILED —— 锚点按世界轴写，转了就不对"],
               size=20, gutter=False, hl=(0,))
    caption(d, "T06 这张图就是没做完的证据：墙改对了，玻璃还是方的。写在提交说明第 4 节。")


def s_adv(d, im):
    d.text((88, 140), "对抗样本", font=mz(24), fill=ACC)
    text(d, (88, 178), "作弊会被谁抓住", b(52), TXT)
    cards = [
        ("adv_gate", "GATE_BLOCKED", "SURVEY 阶段直接调用测量", ["越界工具不在该阶段白名单", "3 轮后终止，未产出答案"], 3),
        ("adv_fab", "AUDIT_FAILED", "凭空编一个数字提交", ["审计逐条列出无法溯源的数值", "20 轮后判失败，账本留痕"], 20),
    ]
    for i, (tag, status, what, subs, turns) in enumerate(cards):
        x0 = 88 + i * 900
        panel(d, (x0, 270, x0 + 856, 700), fill="#141a22")
        d.text((x0 + 36, 306), tag, font=mz(26), fill=MUT)
        d.rounded_rectangle((x0 + 36, 352, x0 + 36 + m(32).getlength(status) + 44, 412),
                            radius=10, fill="#2a1512", outline=RED, width=2)
        d.text((x0 + 58, 366), status, font=mz(32), fill="#ff9c92")
        d.text((x0 + 36, 448), what, font=b(30), fill=TXT)
        for j, s in enumerate(subs):
            d.text((x0 + 36, 512 + j * 46), "· " + s, font=r(25), fill=MUT)
        d.text((x0 + 36, 626), "账本留痕：runs/agent_matrix.md", font=mz(22), fill=MUT)
    panel(d, (88, 730, 1832, 858), fill=CODEBG)
    d.text((112, 748), "runs/agent_matrix.md 原文（两行）", font=mz(19), fill=MUT)
    rows = ["| 越界：SURVEY 直接测量 | 对抗样本 | GATE_BLOCKED | 3 轮 | 未产出答案  |",
            "| 编造数字提交         | 对抗样本 | AUDIT_FAILED | 20 轮 | 逐条无法溯源 |"]
    for i, s_ in enumerate(rows):
        d.text((112, 782 + i * 34), s_, font=mz(20), fill="#cfdae7")
    text(d, (88, 884), "两条都不是我说的 —— 是账本里记着的两行。", r(26), "#b9c8d8")
    caption(d, "跳过识别会被阶段门控拦下；编的数会被审计点名，账本留痕。")


def s_bench(d, im, rows):
    d.text((88, 128), "结果", font=mz(24), fill=ACC)
    text(d, (88, 164), "12 道题各跑 3 次", b(46), TXT)
    x0, y0 = 88, 236
    cols = [(0, "任务"), (120, "类型"), (352, "成功"), (444, "轮次 min/中/max"), (664, "失败模式")]
    for dx, name in cols:
        d.text((x0 + dx + 6, y0), name, font=mz(20), fill=MUT)
    d.line((x0, y0 + 32, x0 + 1150, y0 + 32), fill=LINE, width=1)
    y = y0 + 44
    for row in rows:
        hl = row[0] == "T08"
        if hl:
            d.rectangle((x0, y - 5, x0 + 1150, y + 32), fill="#241413")
        c = "#ff9c92" if hl else TXT
        c2 = "#d9b3ae" if hl else MUT
        d.text((x0 + 6, y), row[0], font=m(20), fill=c)
        d.text((x0 + 126, y), row[1][:9], font=mz(20), fill=c2)
        d.text((x0 + 350, y), row[2], font=m(20), fill=c)
        d.text((x0 + 450, y), row[3], font=m(18), fill=c2)
        mode = row[4]
        while mz(18).getlength(mode) > 470 and len(mode) > 4:
            mode = mode[:-2]
        d.text((x0 + 670, y), mode, font=mz(18), fill=c2)
        y += 38
    panel(d, (1266, 236, 1832, 520), fill=PANEL)
    d.text((1300, 258), "22 / 36", font=b(64), fill=TXT)
    d.text((1300, 348), "通过率 61%（1.5 那轮 21/36）", font=r(22), fill=MUT)
    d.text((1300, 386), "T08 0/3 · T03 1/3 · T05 1/3", font=mz(20), fill=RED)
    d.text((1300, 424), "轮次中位普遍 +20~30（门控的代价）", font=r(20), fill=MUT)
    panel(d, (1266, 546, 1832, 878), fill=PANEL)
    d.text((1300, 568), "T08 根因（已查实）", font=b(23), fill=TXT)
    for i, s_ in enumerate(["门扇建模时没合上：法向 (-0.42, 0.91, 0)",
                           "距平行墙面还差 25°，且整扇在墙外",
                           "→ 先摆正到 0°，再扫 0→90",
                           "这一步规划没走通；工具是够的"]):
        d.text((1300, 612 + i * 52), s_, font=r(20), fill=MUT)
    caption(d, "T08 三次全挂：门扇没合上、离墙还有 25 度；要先摆正再扫，这一步没走通。")


def s_end(d, im):
    d.text((88, 140), "仓库", font=mz(24), fill=ACC)
    text(d, (88, 178), "没有一道题写在代码里", b(52), TXT)
    code_block(im, d, (88, 280, 940, 880), [
        "hack26/",
        "├─ docs/SUBMISSION.md   完成度 / 未完成 / 后续",
        "├─ docs/video-script.md 本片逐镜脚本",
        "├─ docs/demo/           成片 demo.mp4 · 快照 · 观测页",
        "└─ sandbox/",
        "   ├─ agent/           编排 · 审层 · 账本",
        "   ├─ tools/           43 个算子（无题号）",
        "   ├─ tasks/           12 张任务卡",
        "   ├─ viz/             快照 / 视频合成",
        "   ├─ reproduce.sh     一条命令重造全部产物",
        "   ├─ verify_edits.py  只读磁盘的 90 项验收",
        "   └─ runs/bench.md    36 次全量的失败模式",
    ], size=21, gutter=False)
    panel(d, (980, 280, 1832, 880), fill=PANEL)
    d.text((1016, 306), "docs/SUBMISSION.md", font=mz(24), fill=MUT)
    toc = ["0  一句话定位", "1  提交物与入口", "2  架构：为什么答案可信",
           "3  完成度：22/36 = 61%", "4  没做完的 8 条（现象·根因·影响）",
           "5  之后打算完善什么", "6  三维快照实测结论", "7  视频怎么做的",
           "8  仓库与权限", "9  提交前自检", "10 邮件正文草稿"]
    y = 344
    for i, s in enumerate(toc):
        col = ACC if s.startswith(("3", "4", "5")) else "#cfdae7"
        d.text((1016, y), s, font=r(23) if i not in (3, 4, 5) else b(23), fill=col)
        y += 46
    caption(d, "代码、任务卡、决策记录、复现脚本都在仓库；没做完的、怎么补、代价多大，写在提交说明里。")
    d.text((88, 916), "回复：hey@ctrlpath.co", font=mz(22), fill=MUT)


# ── 旁白 ─────────────────────────────────────────────────────────────────
SCENES = [
    dict(name="title", label="概述", vo=(
        "一个模型文件，一段自然语言要求，文件里的名称一概不可信。"
        "这条片子只讲一件事：它怎么靠几何，把答案一步步算出来；算不出来的，怎么认。")),
    dict(name="problem", label="问题", vo=(
        "模型文件里的名称、类别、IFC 类型全都不可信：门可能叫 Wall，椅子可能叫 Furniture，"
        "还有好几组不相干的模型塞在同一个文件里。所以这里每一个判断，只能来自形状和位置。")),
    dict(name="layers", label="方法", vo=(
        "做成三层。编排层把一次求解拆成八个阶段，每个阶段只放该阶段的工具，越界直接拒；"
        "工具层四十三个算子，没有一个带题目编号；审计层要求答案里每个数字，"
        "都能在某次工具返回里真实出现过。")),
    dict(name="oneshot", label="一条命令", vo=(
        "一条命令复现全部结果：造变体、跑 agent、跑对照组、跑对抗样本。"
        "同一张任务卡只换格式、单位、朝向，答案必须跟着变换走：距离不变，偏差小于十的负六次方米。")),
    dict(name="replay", label="过程可回看", vo=(
        "过程可以逐步回看：这一步为什么调 select，命中几条，是不是唯一；"
        "右边画面跟着这一步变——不是录像，是这一步 agent 真正拿到的几何。")),
    dict(name="audit", label="可追溯", vo=(
        "每个数字都能追回去。VERIFY 阶段用单条 distance 重算，和批量 rank 对齐；"
        "追溯不到，审计直接点名：这些数字无法追溯到任何证据步骤。")),
    dict(name="write", label="写层", vo=(
        "写层更狠：改完必须落盘，必须把写出的文件读回来，才允许报告。"
        "T07 布尔稳定通过；T06 后墙从方洞改成圆洞，墙改对了，可玻璃还是方的"
        "——这张图就是没做完的证据。")),
    dict(name="adv", label="对抗样本", vo=(
        "两个对抗样本：跳过识别直接测，被阶段门控拦在 gate blocked；"
        "凭空编一个数，被判 audit failed。这两条不是我说的，是账本里记着的。")),
    dict(name="bench", label="结果", vo=(
        "诚实说没做完的：十二道题各跑三次，三十六次过二十二。T08 开门碰椅子三次全挂，"
        "根因是门扇建模时没合上、离墙还有二十五度，要先摆正再扫；还有一次是编排层自己写错话，"
        "落盘后还提示 emit 没做，agent 就反复重写直到耗尽轮次——这条已经修了。")),
    # 这一镜不是静帧：viz/record.py 驱动真页面录下来的屏（点运行列表 → 回放 → 点答案）。
    dict(name="rec", label="回看一次运行", clip="record.mp4", vo=(
        "表上那些数是三次跑出来的。把其中一次摊开看：门扇所在平面和墙面成多少度，"
        "二十二轮、五十六个事件。点回放，阶段自己往下走，右边那张图就是这一步真正拿到的几何。"
        "再点答案里的六十五度——它把你带回算出它的那次调用。")),
    dict(name="end", label="仓库", vo=(
        "代码、任务卡、决策记录、复现脚本都在仓库里；模型和运行产物不入库，一条命令重造。"
        "没做完的、怎么补、代价多大，都写在提交说明里。片子到这里，剩下的交给仓库。")),
]


def tts(text, out_mp3, voice="zh-CN-YunxiNeural", rate="-5%"):
    import asyncio
    import edge_tts
    async def go():
        await edge_tts.Communicate(text, voice, rate=rate).save(out_mp3)
    asyncio.run(go())


def dur_of(p):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", p], text=True).strip()
    return float(out)


def sh(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.stderr.write((p.stderr or "")[-2500:])
        raise SystemExit("ffmpeg 失败：%s" % " ".join(cmd[:6]))
    return p


def bench_rows():
    """只读 runs/bench.md §1.8 的 12 行，保证片里的数字与文档同源、不手抄。"""
    p = os.path.join(SAND, "runs", "bench.md")
    lines = open(p, encoding="utf-8").read().splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.startswith("## 1.8"))
    except StopIteration:
        raise SystemExit("bench.md 里找不到 §1.8")
    rows = []
    for ln in lines[i:]:
        if ln.startswith("## ") and rows:
            break
        if not (ln.startswith("| T") or ln.startswith("| CASE")):
            continue
        c = [x.strip().strip("*") for x in ln.strip().strip("|").split("|")]
        if len(c) < 8:
            continue
        # 任务 | 类型 | n | 成功 | 轮次 | tokens | 耗时 | 失败模式
        rows.append((c[0], c[1].replace(" . ", " · "), c[3], c[4], c[7]))
    if len(rows) != 12:
        raise SystemExit("§1.8 表应有 12 行，读到 %d 行" % len(rows))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides-only", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    adir = os.path.join(WORK, "audio")
    sdir = os.path.join(WORK, "slides")
    cdir = os.path.join(WORK, "clips")
    for x in (adir, sdir, cdir):
        os.makedirs(x, exist_ok=True)

    snap_room = Image.open(os.path.join(DEMO, "snap_room.png")).convert("RGB")
    snap_t07 = Image.open(os.path.join(DEMO, "snap_t07.png")).convert("RGB")
    snap_t06 = Image.open(os.path.join(DEMO, "snap_t06.png")).convert("RGB")
    shot = Image.open(os.path.join(DEMO, "screenshot.png")).convert("RGB")
    rows = bench_rows()

    imgs = []
    for i, sc in enumerate(SCENES):
        if sc.get("clip"):
            # 这一镜是录屏，没有排版静帧：从片段里抽一帧当占位（--slides-only 与封面用）
            src = os.path.join(cdir, sc["clip"])
            if not os.path.exists(src):
                raise SystemExit("缺 %s —— 先跑 python viz/record.py 录屏" % src)
            path = os.path.join(sdir, "s%02d_%s.png" % (i, sc["name"]))
            sh(["ffmpeg", "-y", "-ss", "12", "-i", src, "-frames:v", "1", path])
            imgs.append(path)
            continue
        im, d = new_slide()
        if sc["name"] == "title":
            s_title(d, im, sc)
        else:
            chrome(im, d, i, sc["label"], len(SCENES))
            {"problem": lambda: s_problem(d, im, snap_room),
             "layers": lambda: s_layers(d, im, sc),
             "oneshot": lambda: s_oneshot(d, im, sc),
             "replay": lambda: s_replay(im, d, shot),
             "audit": lambda: s_audit(im, d),
             "write": lambda: s_write(im, d, snap_t07, snap_t06),
             "adv": lambda: s_adv(d, im),
             "bench": lambda: s_bench(d, im, rows),
             "end": lambda: s_end(d, im)}[sc["name"]]()
        path = os.path.join(sdir, "s%02d_%s.png" % (i, sc["name"]))
        im.save(path)
        imgs.append(path)

    if a.slides_only:
        print("静帧：%s" % sdir)
        return

    # 1) 旁白 + 每镜时长
    durs, auds = [], []
    for i, sc in enumerate(SCENES):
        # 缓存名带内容指纹：镜序变了、旁白改了一个字，都不会拿旧音频顶上
        # （上一版按序号缓存，插一镜之后 s09 的旧旁白被新镜误用）
        tag = "" if not sc.get("vo") else "_" + hashlib.md5(sc["vo"].encode("utf-8")).hexdigest()[:6]
        mp3 = os.path.join(adir, "s%02d%s.mp3" % (i, tag))
        if sc.get("vo"):
            if not os.path.exists(mp3) or os.path.getsize(mp3) < 1000:
                tts(sc["vo"], mp3)
            ad = dur_of(mp3)
            durs.append(ad + 0.55)
            auds.append(mp3)
        else:
            durs.append(sc.get("dur_hint") or 5.0)
            auds.append(None)
        print("  %02d %-8s %5.1fs" % (i, sc["name"], durs[-1]))

    # 2) 每镜：静帧 + 缓慢平移 → 带淡入淡出的无声片段
    clips, total = [], 0.0
    for i, (sc, dd) in enumerate(zip(SCENES, durs)):
        out = os.path.join(cdir, "c%02d.mp4" % i)
        fade = ("fade=t=in:st=0:d=0.30,fade=t=out:st=%.2f:d=0.30,format=yuv420p"
                % (dd - 0.32))
        if sc.get("clip"):
            # 录屏镜：实拍画面，不加缓推（缓推是给静帧的，实拍再推会晕）。
            # 旁白比录屏长时用 tpad 定格最后一帧，别让 -stream_loop 把开头跳回来。
            src = os.path.join(cdir, sc["clip"])
            vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
                  "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=0x0b0f14,fps=%d,"
                  "tpad=stop_mode=clone:stop_duration=10,%s" % (W, H, W, H, FPS, fade))
            sh(["ffmpeg", "-y", "-i", src, "-t", "%.3f" % dd, "-vf", vf,
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", out])
            clips.append(out)
            total += dd
            continue
        pan = 26 if i % 2 == 0 else -26
        # 只放大 2%（多出 20px 纵向余量），且从**顶部**裁：页眉的 46px 上边距必须留住，
        # 之前居中裁会吃掉大半页眉（第一版成片里标题几乎贴到画面顶边）。
        vf = ("scale=%d:%d,crop=%d:%d:x='(iw-ow)/2+%d*(t/%.3f-0.5)':y=0,"
              "fade=t=in:st=0:d=0.30,fade=t=out:st=%.2f:d=0.30,format=yuv420p"
              % (W + 60, H + 20, W, H, pan, dd, dd - 0.32))
        sh(["ffmpeg", "-y", "-loop", "1", "-framerate", str(FPS), "-i", imgs[i],
            "-t", "%.3f" % dd, "-vf", vf, "-c:v", "libx264", "-preset", "medium",
            "-crf", "18", "-pix_fmt", "yuv420p", out])
        clips.append(out)
        total += dd

    # 3) 视频轨拼接
    lst = os.path.join(cdir, "v.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for c in clips:
            f.write("file '%s'\n" % c.replace("\\", "/"))
    vid = os.path.join(cdir, "video.mp4")
    sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", vid])

    # 4) 音轨：没有旁白的镜（片头）要补等长静音，否则 -shortest 会把结尾那 8 秒裁掉
    ins, fl, idx = [], [], 0
    for i, (sc, dd) in enumerate(zip(SCENES, durs)):
        if auds[i]:
            ins += ["-i", auds[i]]
        else:
            ins += ["-f", "lavfi", "-t", "%.3f" % dd, "-i", "anullsrc=r=48000:cl=stereo"]
        fl.append("[%d:a]apad=pad_dur=1,atrim=0:%.3f,asetpts=N/SR/TB[a%d]" % (idx, dd, idx))
        idx += 1
    fc = ";".join(fl) + ";" + "".join("[a%d]" % k for k in range(idx)) + \
         "concat=n=%d:v=0:a=1[loud];[loud]loudnorm=I=-16:TP=-1.5:LRA=11[aout]" % idx
    aud = os.path.join(cdir, "audio.m4a")
    sh(["ffmpeg", "-y"] + ins + ["-filter_complex", fc, "-map", "[aout]",
                                 "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", aud])
    sh(["ffmpeg", "-y", "-i", vid, "-i", aud, "-c:v", "copy", "-c:a", "copy",
        "-shortest", "-movflags", "+faststart", a.out])

    # 5) 字幕（按镜起止时间，旁白原文）
    srt = os.path.join(WORK, "demo.srt")
    t, n = 0.0, 1
    def ts(x):
        h_, r_ = divmod(x, 3600)
        m_, s_ = divmod(r_, 60)
        return "%02d:%02d:%02d,%03d" % (h_, m_, s_, int((s_ - int(s_)) * 1000))
    with open(srt, "w", encoding="utf-8") as f:
        for sc, dd in zip(SCENES, durs):
            if sc.get("vo"):
                f.write("%d\n%s --> %s\n%s\n\n" % (n, ts(t + 0.15), ts(t + dd - 0.1), sc["vo"]))
                n += 1
            t += dd
    print("成片：%s  %.1fs" % (a.out, total))


if __name__ == "__main__":
    main()
