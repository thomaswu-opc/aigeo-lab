# -*- coding: utf-8 -*-
"""snap3d.py — 用 three.js 出一张「可复核的三维快照」。

和 `viz/render.py` 的分工（两者都保留，不是替代关系）：

  * `render.py` —— 纯 numpy + PIL 的软件光栅，**故意不用浏览器**：无显卡、无网络、
    无 node，评委 `python viz/render.py` 就能重跑，出图和账本里的步骤一一对应。
    代价是只有正交投影 + 平涂，看一眼就够，谈不上好看。
  * `snap3d.py`（本文件）—— 同一批三角形交给 three.js 渲：透视、真实光照、描边、
    抗锯齿都白送，还能顺手导出一个可以鼠标转的 `view.html`。
    代价是多一个 600 KB 的 `three.min.js`（已入库，不走 CDN）和一次无头浏览器截图。

为什么快照要「自己带几何」而不是让浏览器去加载 glTF：
    GLTFLoader 不在 three.min.js 里（那是个附加模块），引 CDN 就违背「离线可复现」。
    所以这里把 Nx3 顶点 / Mx3 面片直接序列化进 HTML，浏览器端只做 `BufferGeometry`，
    没有任何 IO —— 单文件双击即开，评审不用起服务。

用法：
    python viz/snap3d.py --model ../pkg/AI-Geometry-Models/IFC/AI_Geometry_Input.ifc \\
                        --out runs/snap_room.png --yaw 35 --pitch 22
    python viz/snap3d.py --model runs/edit07/scene.gltf --out runs/snap_t07.html --html
    python viz/snap3d.py --model X.ifc --only C011,C012,C017 --out runs/snap_door.png

截图走 `msedge --headless=new --screenshot`（Windows）/ `chrome`（其它平台），
画布尺寸由 `--w/--h` 决定，DPR 由 `--dpr` 决定。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core.runtime import Bus  # noqa: E402
from tools import ops  # noqa: E402

# 配色：按实体序号取，稳定且互相分得开。墙面地板用低饱和，构件用高饱和 ——
# 一眼能分出「背景壳体」和「这道题在问的东西」。
# 配色分两层：壳体（地板墙）用低饱和灰蓝，被选中的构件（--hi）用高饱和强调色。
# 早先是一整条彩虹按序号取色，渲出来墙是橙的、地板是绿的 —— 三维信息全在，但没人愿意看。
NEUTRAL = ["#d9dfe5", "#cfd7df", "#c6ced7", "#bfc8d2", "#d4dae0", "#c9d2da"]
ACCENT = ["#c25a2e", "#2f9163", "#7d5bb5", "#b8791a", "#1c8a8a"]

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>%(title)s</title>
<style>
  html,body{margin:0;height:100%%;background:%(bg)s;overflow:hidden;
            font:13px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;color:#e8edf2}
  #c{display:block;width:100%%;height:100%%}
  #hud{position:fixed;left:16px;bottom:14px;color:#9fb0bd;font-family:Consolas,monospace;
       font-size:12px;pointer-events:none}
  #hud b{color:#e8edf2;font-weight:600}
</style></head>
<body><canvas id="c"></canvas>
<div id="hud"><b>%(title)s</b> · %(n_solids)d 实体 / %(n_tris)d 面 · 拖动旋转，滚轮缩放</div>
<script>%(three)s</script>
<script>
const DATA = %(data)s;
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({canvas, antialias:true, preserveDrawingBuffer:true});
renderer.setPixelRatio(%(dpr)s);
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.shadowMap.enabled = false;
// 色调映射 + 曝光：白模 + 三盏灯很容易过曝成一片白纸，ACES 收一下高光才有体积感
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = %(exposure)s;
const scene = new THREE.Scene();
scene.background = new THREE.Color('%(bg)s');
const cam = new THREE.PerspectiveCamera(38, window.innerWidth/window.innerHeight, 0.01, 4000);
// 场景整体尺寸：相机距离和描边宽度都按它缩放，换模型不用改参数
const box = new THREE.Box3(new THREE.Vector3(...DATA.lo), new THREE.Vector3(...DATA.hi));
const ctr = box.getCenter(new THREE.Vector3());
const rad = Math.max(box.getSize(new THREE.Vector3()).length()/2, 0.05);
const halfFov = 38/2 * Math.PI/180;
// 按视锥反算距离：rad 是包围盒对角线的一半，要它整好落在竖直视场里，距离就是 rad/sin(halfFov)。
// 早先写死 rad*2.35，物体少的时候框得太近，图被裁掉一半（实测 T07 只剩两个色块）。
let yaw = DATA.yaw * Math.PI/180, pitch = DATA.pitch * Math.PI/180, dist = rad/Math.sin(halfFov)*1.12;
function place(){
  cam.position.set(ctr.x + dist*Math.cos(pitch)*Math.cos(yaw),
                   ctr.y + dist*Math.cos(pitch)*Math.sin(yaw),
                   ctr.z + dist*Math.sin(pitch));
  cam.lookAt(ctr);
}
place();
scene.add(new THREE.HemisphereLight(0xdfe9f2, 0x2a3038, 0.62));
const key = new THREE.DirectionalLight(0xffffff, 0.95); key.position.set(1,-1.3,1.8); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.32); fill.position.set(-1.4,0.9,-0.6); scene.add(fill);
// 地面网格：给眼睛一个水平参照，不然透视下看不出构件是不是落地
if (DATA.grid){
  const grid = new THREE.GridHelper(rad*4, 24, 0x39424c, 0x2b333b);
  grid.position.set(ctr.x, box.min.z - rad*0.02, ctr.y);
  scene.add(grid);
}
const lineMat = new THREE.LineBasicMaterial({color:0x0e1318, transparent:true, opacity:0.55});
for (const s of DATA.solids){
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(s.v), 3));
  g.setIndex(s.f); g.computeVertexNormals();
  const m = new THREE.MeshStandardMaterial({color:s.c, metalness:0.02, roughness:0.82,
                                            flatShading:true, side:THREE.DoubleSide});
  scene.add(new THREE.Mesh(g, m));
  // 描边用 EdgesGeometry：按 30° 阈值只留硬折边，三角化的斜边不画，图才不脏
  const eg = new THREE.EdgesGeometry(g, 30);
  if (eg.attributes.position.count < 20000) scene.add(new THREE.LineSegments(eg, lineMat));
}
// 鼠标交互：够用就好（轨道 + 滚轮），不引 OrbitControls —— 它也不在 three.min.js 里
let drag = false, lx = 0, ly = 0;
canvas.addEventListener('pointerdown', e=>{drag=true; lx=e.clientX; ly=e.clientY;});
window.addEventListener('pointerup', ()=>drag=false);
window.addEventListener('pointermove', e=>{
  if(!drag) return;
  yaw -= (e.clientX-lx)*0.008; pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY-ly)*0.006));
  lx=e.clientX; ly=e.clientY; place();
});
canvas.addEventListener('wheel', e=>{e.preventDefault();
  dist = Math.max(rad*0.35, Math.min(rad*9, dist*(1 + Math.sign(e.deltaY)*0.08))); place();}, {passive:false});
window.addEventListener('resize', ()=>{
  cam.aspect = window.innerWidth/window.innerHeight; cam.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight, false);
});
// 必须常驻 rAF：无头截图的时机是 load 之后，只渲一帧时截到的是**空画布**
// （合成器还没提交那一帧）。而 `--virtual-time-budget` 配 rAF 又会把渲染进程挂死 ——
// 所以只留 rAF、不加虚拟时间，靠「浏览器自己挑一帧」。
(function loop(){ requestAnimationFrame(loop); renderer.render(scene, cam); })();
</script></body></html>
"""


class _NullLedger:
    """快照只读模型，不产生决策；账本留空的替身，免得在仓库里写临时文件。"""
    def append(self, kind, payload=None):
        return {}


def load_solids(model, only=None, near=None):
    bus = Bus(_NullLedger())
    out = ops.t_load(bus, model)
    solids = list(bus.scene)
    if near:
        # 模型文件里常并排放着好几个不相干的模型（房间 + 火箭 + 样品），
        # 全画进来相机会自动退到很远，图就糊了。按连通簇取「包含 near 的那一组」。
        grp = ops.t_clusters(bus, [s.sid for s in solids], tol=1.0)
        keep = set()
        for g in (grp.get("groups") or []):
            if str(near).upper() in {str(x).upper() for x in g.get("sids") or []}:
                keep = {str(x).upper() for x in g.get("sids") or []}
                break
        if not keep:
            raise SystemExit("--near %s 不属于任何簇（先跑 clusters 看看）" % near)
        solids = [s for s in solids if str(s.sid).upper() in keep]
    if only:
        want = {x.strip().upper() for x in only.split(",") if x.strip()}
        solids = [s for s in solids if str(s.sid).upper() in want]
    if not solids:
        raise SystemExit("没有可画的实体（--only 过滤掉了全部？）")
    return out, solids


def build_payload(solids, yaw, pitch, hi=(), grid=True):
    lo3 = np.array([np.inf] * 3)
    hi3 = np.array([-np.inf] * 3)
    data = {"solids": [], "yaw": yaw, "pitch": pitch, "grid": bool(grid)}
    n_tris = 0
    for i, s in enumerate(solids):
        V = np.asarray(s.P, float)
        F = np.asarray(s.F, int)
        if not len(V) or not len(F):
            continue
        lo3 = np.minimum(lo3, V.min(axis=0))
        hi3 = np.maximum(hi3, V.max(axis=0))
        sid = str(s.sid)
        # 有 --hi 时：被点名的构件强调色，其余一律中性；没有 --hi 且实体很少（纯构件图）时
        # 才让每个实体自成一色 —— 否则整间房子的墙会各是一种颜色，图就废了。
        if hi and sid.upper() in hi:
            col = ACCENT[list(hi).index(sid.upper()) % len(ACCENT)]
        elif hi or len(solids) > 3:
            col = NEUTRAL[i % len(NEUTRAL)]
        else:
            col = ACCENT[i % len(ACCENT)]
        data["solids"].append({
            "sid": sid,
            "c": col,
            "v": [round(float(x), 5) for x in V.reshape(-1)],
            "f": [int(x) for x in F.reshape(-1)],
        })
        n_tris += len(F)
    data["lo"] = [round(float(x), 5) for x in lo3]
    data["hi"] = [round(float(x), 5) for x in hi3]
    return data, n_tris


def write_html(data, n_tris, out, dpr, bg, title, inline=True):
    three = open(os.path.join(HERE, "lib", "three.min.js"), encoding="utf-8").read() \
        if inline else ""
    if not inline:
        rel = os.path.relpath(os.path.join(HERE, "lib", "three.min.js"),
                              os.path.dirname(os.path.abspath(out))).replace("\\", "/")
        html = HTML % {"title": title, "bg": bg, "n_solids": len(data["solids"]),
                       "n_tris": n_tris, "three": "", "data": json.dumps(data),
                       "dpr": dpr, "exposure": 1.0}
        html = html.replace("<script></script>",
                            '<script src="%s"></script>' % rel, 1)
    else:
        html = HTML % {"title": title, "bg": bg, "n_solids": len(data["solids"]),
                       "n_tris": n_tris, "three": three, "data": json.dumps(data),
                       "dpr": dpr, "exposure": 1.0}
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out


def _browser():
    cands = [
        os.environ.get("SNAP_BROWSER"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
    ]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return shutil.which("chrome") or shutil.which("msedge") or shutil.which("chromium")


def shoot(html_path, png_path, w, h, wait_ms=2500):
    """无头截图。WebGL 在无头里必须显式开 SwiftShader，否则 canvas 是黑的（踩过）。"""
    b = _browser()
    if not b:
        raise SystemExit("找不到浏览器：设 SNAP_BROWSER，或改用 --html 自己截")
    url = "file:///" + os.path.abspath(html_path).replace("\\", "/")
    # 不要加 --virtual-time-budget：它和 requestAnimationFrame 一起用会让渲染进程挂住
    # （实测「Abnormal renderer termination」，白等两分钟）。页面已经在 load 时同步渲过一帧，
    # 默认「load 后截图」的时机就够。
    cmd = [b, "--headless=new", "--disable-gpu", "--enable-unsafe-swiftshader",
           "--use-angle=swiftshader", "--hide-scrollbars", "--force-device-scale-factor=1",
           "--window-size=%d,%d" % (w, h),
           "--screenshot=" + os.path.abspath(png_path), url]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not os.path.exists(png_path):
        raise SystemExit("截图失败：%s\n%s" % (p.returncode, (p.stderr or "")[-800:]))
    return png_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="只画这些 sid，逗号分隔")
    ap.add_argument("--near", default="", help="只画「包含该 sid 的连通簇」")
    ap.add_argument("--hi", default="", help="这些 sid 用强调色（其余中性灰）")
    ap.add_argument("--yaw", type=float, default=35.0)
    ap.add_argument("--pitch", type=float, default=22.0)
    ap.add_argument("--w", type=int, default=1600)
    ap.add_argument("--h", type=int, default=1000)
    ap.add_argument("--dpr", type=float, default=2.0)
    ap.add_argument("--bg", default="#171c21")
    ap.add_argument("--title", default="几何快照")
    ap.add_argument("--html", action="store_true", help="只出交互页，不截图")
    ap.add_argument("--grid", action="store_true",
                    help="画地面网格（默认关：网格平面会穿进房间，透过墙面显出一道道直线，实测很脏）")
    ap.add_argument("--no-inline", action="store_true", help="three.js 走相对路径而非内联")
    ap.add_argument("--keep", action="store_true", help="截图后保留中间 HTML")
    a = ap.parse_args()

    out_dict, solids = load_solids(a.model, a.only, a.near or None)
    hi = tuple(x.strip().upper() for x in a.hi.split(",") if x.strip())
    data, n_tris = build_payload(solids, a.yaw, a.pitch, hi, grid=a.grid)
    html_path = a.out if a.html else os.path.splitext(a.out)[0] + ".snap.html"
    write_html(data, n_tris, html_path, a.dpr, a.bg, a.title, inline=not a.no_inline)
    print("实体 %d · 面 %d · %s" % (len(data["solids"]), n_tris, html_path))
    if a.html:
        return
    shoot(html_path, a.out, a.w, a.h)
    print("已存", a.out)
    if not a.keep:
        os.remove(html_path)


if __name__ == "__main__":
    main()
