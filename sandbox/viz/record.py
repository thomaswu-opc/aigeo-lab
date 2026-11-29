#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""录一段「在观测台里回看历史运行」的屏。

不是造动画：起 view.py 的静态服务，用 Playwright 驱动真页面（点运行列表、点回放、
点某一步的事件、滚右栏看答案），边操作边按真实时间戳抓帧，最后按时间戳合成 VFR 视频。
录制时叠一个光标（页面截图不带鼠标），点击处画一圈扩散，看着才像录屏。

    python viz/record.py                       # 默认录 bench_T01_3_3，出 docs/video/clips/record.mp4
    python viz/record.py --tag bench_T10_2     # 换一条历史运行

依赖：playwright（`pip install playwright`，复用系统 Edge，不用下 chromium）、ffmpeg。
"""
import argparse
import io
import os
import socket
import subprocess
import sys
import time

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SAND = os.path.dirname(HERE)
ROOT = os.path.dirname(SAND)
WORK = os.path.join(ROOT, "docs", "video")
CLIPS = os.path.join(WORK, "clips")

# 1920 宽下右栏只有 392px，帧图（1280×720）被缩到 368px，进视频后基本看不清。
# 录的时候把右栏放宽到 560：数据、交互一模一样，只是取景。窗口 <1180px 时右栏会被 CSS 整个隐藏。
VIEW_W, VIEW_H = 1600, 900
INJECT = "main{grid-template-columns:200px minmax(0,1fr) 560px !important}"

# 时间轴（秒，相对开录）。每个动作先移动鼠标再点，坐标由元素 bounding box 算，
# 这样光标正好落在按钮上，不会「隔空点击」。
def timeline(tag):
    return [
        (1.2, ("click", '.run[data-tag="%s"]' % tag)),   # 从「关键运行」里挑这条历史跑
        (3.6, ("click", "#speed")),                      # 1× → 2×，让阶段推进看得见
        (4.3, ("click", "#play")),                       # ▶ 回放
        (10.6, ("click", "#play")),                      # ⏸ 暂停
        (11.4, ("click_ev", ".ev.ph-MEASURE")),          # 跳到测量那一步（右侧几何跟着换）
        # 答案区每一行都可点：点「65」就跳回产生它的那次 angle 调用 —— 这是全片的主张，值得在片子里做一次
        (13.9, ("click", "#ansbox .ansrow")),
        # 回到「唯一命中 C011」那一步：右侧帧会切到门扇被单独高亮的那张，收在信息最密的一帧上
        (16.2, ("click_ev", '.ev[data-step="door_leaf"]')),
        # 收在门扇被单独高亮的那张帧上：followScene 只会「往前找最近的帧」，
        # 点早先的步骤不会自动退回去，所以要像人一样点右栏的「‹」往回翻两帧。
        (17.1, ("click", "#sl")),
        (17.7, ("click", "#sl")),
        (19.6, ("end", None)),
    ]


# ── 光标 ────────────────────────────────────────────────────────────────
def draw_cursor(buf, xy, click_age):
    """把鼠标点画进截图：白环 + 深描边；click_age 在 0~0.45s 内画一圈扩散。"""
    im = Image.open(io.BytesIO(buf)).convert("RGB")
    cx, cy = xy
    r = 26 if click_age is not None and click_age < 0.45 else 16
    box = (max(0, int(cx) - r - 6), max(0, int(cy) - r - 6),
           min(im.width, int(cx) + r + 6), min(im.height, int(cy) + r + 6))
    if box[2] <= box[0] or box[3] <= box[1]:
        return im
    tile = im.crop(box).convert("RGBA")
    ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    px, py = cx - box[0], cy - box[1]
    if click_age is not None and click_age < 0.45:
        k = click_age / 0.45
        rr = 8 + 18 * k
        d.ellipse((px - rr, py - rr, px + rr, py + rr), outline=(232, 148, 62, int(190 * (1 - k))), width=3)
    d.ellipse((px - 8, py - 8, px + 8, py + 8), fill=(255, 255, 255, 235), outline=(24, 30, 36, 240), width=2)
    d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(24, 30, 36, 240))
    im.paste(Image.alpha_composite(tile, ov).convert("RGB"), box)
    return im


def free_port(prefer=8799):
    for p in range(prefer, prefer + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise SystemExit("找不到空闲端口")


def wait_http(url, timeout=20):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=1).read(64)
            return True
        except Exception:
            time.sleep(0.25)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bench_T01_3_3")
    ap.add_argument("--out", default=os.path.join(CLIPS, "record.mp4"))
    ap.add_argument("--fps", type=int, default=30, help="输出帧率（抓帧是变间隔的，合成时重采样到这个帧率）")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()

    os.makedirs(os.path.join(WORK, "rec"), exist_ok=True)
    tdir = os.path.join(WORK, "rec")
    for f in os.listdir(tdir):
        if f.endswith(".jpg") or f.endswith(".txt"):
            os.remove(os.path.join(tdir, f))

    port = free_port()
    srv = subprocess.Popen([sys.executable, "view.py", "serve", "--port", str(port)],
                           cwd=SAND, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = "http://127.0.0.1:%d/" % port
    try:
        if not wait_http(base):
            raise SystemExit("view.py 没起来（端口 %d）" % port)

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            br = p.chromium.launch(channel="msedge", headless=True,
                                   args=["--hide-scrollbars", "--force-device-scale-factor=1"])
            pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)[:120]))
            pg.goto(base, wait_until="load")
            pg.wait_for_selector("#feed .ev", timeout=25000)
            pg.add_style_tag(content=INJECT)     # 放宽右栏（见文件头注释）
            pg.wait_for_timeout(1200)            # 等帧图与首屏布局稳定

            box = pg.evaluate("""() => {
                const r = s => { const e = document.querySelector(s); if(!e) return null;
                  const b = e.getBoundingClientRect(); return {x:b.x,y:b.y,w:b.width,h:b.height}; };
                return {runs:r('#runs'), feed:r('#feed'), panel:r('#panel'), play:r('#play')};
            }""")
            print("布局", {k: (None if v is None else [round(v["x"]), round(v["y"]), round(v["w"]), round(v["h"])])
                          for k, v in box.items()})

            cur = [VIEW_W * 0.55, VIEW_H * 0.5]
            click_t = [None]

            def point(sel):
                b = pg.eval_on_selector(sel, "e=>{const r=e.getBoundingClientRect();"
                                               "return {x:r.x+r.width/2,y:r.y+r.height/2}}")
                return b["x"], b["y"]

            def do(act):
                kind, arg = act
                if kind == "click":
                    if pg.locator(arg).count() == 0:
                        print("  跳过（找不到）", arg)
                        return
                    pg.locator(arg).first.scroll_into_view_if_needed()
                    pg.wait_for_timeout(120)
                    x, y = point(arg)
                    pg.mouse.move(x, y, steps=8)
                    cur[0], cur[1] = x, y
                    pg.wait_for_timeout(90)
                    click_t[0] = time.time()
                    pg.mouse.click(x, y)
                elif kind == "click_ev":
                    loc = pg.locator(arg).first
                    loc.scroll_into_view_if_needed()
                    pg.wait_for_timeout(450)          # 让平滑滚动落定，避免点空
                    b = loc.bounding_box()
                    x, y = b["x"] + b["width"] / 2, b["y"] + min(26, b["height"] / 2)
                    pg.mouse.move(x, y, steps=8)
                    cur[0], cur[1] = x, y
                    pg.wait_for_timeout(100)
                    click_t[0] = time.time()
                    pg.mouse.click(x, y)
                elif kind == "zoom_shot":
                    pg.eval_on_selector("#panel", "e=>e.scrollTo({top:e.scrollHeight,behavior:'smooth'})")
                    cur[0], cur[1] = VIEW_W - 300, VIEW_H - 260
                    try:
                        pg.mouse.move(cur[0], cur[1], steps=10)
                    except Exception:
                        pass
                elif kind == "end":
                    pass

            acts = timeline(a.tag)
            frames, t0 = [], time.time()
            nxt = 0
            while True:
                t = time.time() - t0
                while nxt < len(acts) and acts[nxt][0] <= t:
                    print("  %5.2fs %s %s" % (t, acts[nxt][1][0], acts[nxt][1][1] or ""))
                    do(acts[nxt][1])
                    nxt += 1
                buf = pg.screenshot(type="jpeg", quality=87)
                age = None if click_t[0] is None else time.time() - click_t[0]
                if age is not None and age > 1.2:
                    age = None
                img = draw_cursor(buf, cur, age)
                fp = os.path.join(tdir, "f%04d.jpg" % len(frames))
                img.save(fp, quality=88)
                frames.append((fp, time.time() - t0))
                if nxt >= len(acts):
                    break
            br.close()
            if errs:
                print("页面报错：", errs[:3])
    finally:
        srv.terminate()

    dur = frames[-1][1]
    print("抓了 %d 帧 / %.1fs → %.1f fps" % (len(frames), dur, len(frames) / max(dur, 1e-6)))

    # 按真实间隔写 concat 清单（VFR），再重采样到固定帧率：抓帧是不均匀的，
    # 直接 -framerate 30 会让画面越跑越快。
    lst = os.path.join(tdir, "frames.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for i, (fp, t) in enumerate(frames):
            nxt_t = frames[i + 1][1] if i + 1 < len(frames) else t + 0.35
            f.write("file '%s'\nduration %.4f\n" % (fp.replace("\\", "/"), max(0.02, nxt_t - t)))
        f.write("file '%s'\n" % frames[-1][0].replace("\\", "/"))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
           "-vf", "fps=%d,scale=1920:1080:flags=lanczos,format=yuv420p" % a.fps,
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", a.out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-1500:])
        raise SystemExit("ffmpeg 合成失败")
    print("片段：%s" % a.out)


if __name__ == "__main__":
    main()
