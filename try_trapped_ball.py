"""Try trapped-ball fill on your own line art.

Interactive (click to fill):
    python try_trapped_ball.py 线稿.png

No window, just write result images:
    python try_trapped_ball.py 线稿.png --batch 输出文件夹 [--radius 5] [--thresh 200]

Left click   fill with the current mode (trapped ball / plain bucket)
Right click  fill with the *other* mode, for quick comparison
Ctrl+Z       undo
Ctrl+wheel   zoom
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from trapped_ball import binarize, load_line_art, plain_bucket, trapped_ball_segment


# ---------------------------------------------------------------- shared helpers
def segment(img, radius, thresh):
    """Label map for the paint bucket at this ball radius (gaps < 2*radius are closed)."""
    return trapped_ball_segment(img, radii=tuple(range(radius, 0, -1)), min_area=1, thresh=thresh)


def random_colors(n, seed=0):
    rng = np.random.default_rng(seed)
    hsv = np.stack([rng.integers(0, 180, n), rng.integers(60, 160, n), rng.integers(200, 256, n)], 1)
    return cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0]


def composite(img_gray, fill_rgb, fill_alpha):
    """White paper + fills, with the line art multiplied on top. Returns RGB."""
    out = np.full(img_gray.shape + (3,), 255, np.float32)
    a = fill_alpha.astype(bool)
    out[a] = fill_rgb[a]
    out *= (img_gray.astype(np.float32) / 255.0)[..., None]
    return out.astype(np.uint8)


def save_rgb(path, rgb):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(path)                      # non-ASCII paths are fine


# ---------------------------------------------------------------- batch mode
def batch(path, out_dir, radius, thresh):
    os.makedirs(out_dir, exist_ok=True)
    img = load_line_art(path)
    free = binarize(img, thresh)
    t = time.perf_counter()
    labels = segment(img, radius, thresh)
    dt = time.perf_counter() - t
    n = int(labels.max())
    cols = random_colors(n + 1)
    seg = composite(img, cols[labels], np.ones_like(free))
    binv = np.where(free[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
    save_rgb(os.path.join(out_dir, "1_binary.png"), binv)
    save_rgb(os.path.join(out_dir, f"2_segments_r{radius}.png"), seg)
    print(f"image {img.shape[1]}x{img.shape[0]}, threshold {thresh}, ball radius {radius}")
    print(f"  line pixels: {100 * (~free).mean():.1f}%")
    print(f"  regions: {n},  segmentation took {dt * 1000:.0f} ms")
    print(f"  wrote {out_dir}/1_binary.png and 2_segments_r{radius}.png")


# ---------------------------------------------------------------- interactive mode
def use_cjk_font(app):
    """Prefer a Simplified-Chinese font for the UI.

    On a Japanese system the default font is usually Japanese-only, and
    simplified-only characters (线 颜 图 阈 …) come out as empty boxes.
    """
    from PySide6.QtGui import QFont, QFontDatabase
    wanted = ["Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "Source Han Sans CN",
              "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Microsoft YaHei", "PingFang SC"]
    have = set(QFontDatabase.families())
    found = [f for f in wanted if f in have]
    if found:
        font = app.font()
        font.setFamilies(found + [font.family()])
        app.setFont(font)
    else:
        print("提示: 没有找到简体中文字体，界面文字可能显示为方框。"
              "可以安装 Noto Sans CJK（例如 sudo apt install fonts-noto-cjk）。")


def gui(path, radius, thresh):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QImage, QKeySequence, QPainter, QShortcut
    from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFormLayout,
                                   QHBoxLayout, QLabel, QMainWindow, QPushButton, QRadioButton,
                                   QScrollArea, QSlider, QWidget)

    class Canvas(QWidget):
        def __init__(self, win):
            super().__init__()
            self.win = win
            self.scale = 1.0
            self.qimg = None

        def set_rgb(self, rgb):
            self.rgb = np.ascontiguousarray(rgb)
            h, w = rgb.shape[:2]
            self.qimg = QImage(self.rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            self.setFixedSize(int(w * self.scale), int(h * self.scale))
            self.update()

        def set_scale(self, s):
            self.scale = max(0.05, min(s, 8.0))
            if self.qimg is not None:
                self.setFixedSize(int(self.qimg.width() * self.scale), int(self.qimg.height() * self.scale))
            self.update()

        def paintEvent(self, _):
            if self.qimg is None:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
            p.scale(self.scale, self.scale)
            p.drawImage(0, 0, self.qimg)

        def mousePressEvent(self, ev):
            x, y = int(ev.position().x() / self.scale), int(ev.position().y() / self.scale)
            other = ev.button() == Qt.RightButton
            self.win.click(x, y, other)

        def wheelEvent(self, ev):
            if ev.modifiers() & Qt.ControlModifier:
                self.win.zoom(1.15 if ev.angleDelta().y() > 0 else 1 / 1.15)
                ev.accept()
            else:
                ev.ignore()

    class Win(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Trapped-ball 测试")
            self.radius, self.thresh = radius, thresh
            self.cache = {}
            self.undo = []
            self.img = None
            self.view = "fill"

            self.canvas = Canvas(self)
            self.scroll = QScrollArea()
            self.scroll.setWidget(self.canvas)
            self.scroll.setAlignment(Qt.AlignCenter)

            panel = QWidget()
            form = QFormLayout(panel)
            self.rb_tb, self.rb_plain = QRadioButton("trapped ball"), QRadioButton("普通油漆桶")
            self.rb_tb.setChecked(True)
            grp = QButtonGroup(self)
            grp.addButton(self.rb_tb); grp.addButton(self.rb_plain)
            row = QHBoxLayout(); row.addWidget(self.rb_tb); row.addWidget(self.rb_plain)
            form.addRow("左键模式", row)
            form.addRow(QLabel("右键 = 用另一种模式填，方便对比"))

            self.sl_r = self._slider(form, "球半径 r", 1, 25, self.radius, self.set_radius)
            form.addRow(QLabel("宽度 < 2r 的缝会被堵住"))
            self.sl_t = self._slider(form, "二值化阈值", 30, 250, self.thresh, self.set_thresh)
            form.addRow(QLabel("比阈值暗的像素算作线"))

            self.cb_rand = QCheckBox("每次点击用随机颜色")
            self.cb_rand.setChecked(True)
            form.addRow(self.cb_rand)

            self.view_btns = {}
            vrow = QHBoxLayout()
            for key, text in (("fill", "填色"), ("binary", "二值化"), ("segments", "整图分割")):
                b = QRadioButton(text)
                b.toggled.connect(lambda on, k=key: on and self.set_view(k))
                vrow.addWidget(b)
                self.view_btns[key] = b
            self.view_btns["fill"].setChecked(True)
            form.addRow("显示", vrow)

            brow = QHBoxLayout()
            for text, fn in (("打开…", self.open), ("撤销", self.do_undo), ("清空", self.clear),
                             ("保存…", self.save), ("适应窗口", self.fit)):
                b = QPushButton(text)
                b.clicked.connect(fn)
                brow.addWidget(b)
            form.addRow(brow)
            self.info = QLabel("打开一张线稿开始")
            self.info.setWordWrap(True)
            form.addRow(self.info)

            QShortcut(QKeySequence.Undo, self, activated=self.do_undo)

            central = QWidget()
            lay = QHBoxLayout(central)
            lay.addWidget(self.scroll, 1)
            panel.setFixedWidth(380)
            lay.addWidget(panel)
            self.setCentralWidget(central)
            self.resize(1300, 850)
            self.rng = np.random.default_rng()

        def _slider(self, form, label, lo, hi, val, fn):
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(val)
            lab = QLabel(str(val))
            lab.setFixedWidth(35)
            s.valueChanged.connect(lambda v: lab.setText(str(v)))
            s.sliderReleased.connect(lambda: fn(s.value()))
            s.valueChanged.connect(lambda v: (not s.isSliderDown()) and fn(v))
            w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(s, 1); h.addWidget(lab)
            form.addRow(label, w)
            return s

        # ---- data
        def load(self, p):
            try:
                self.img = load_line_art(p)
            except ValueError as e:
                self.info.setText(str(e))
                return
            self.path = p
            self.cache.clear()
            self.clear()
            self.setWindowTitle(f"Trapped-ball 测试 — {os.path.basename(p)}")
            self.fit()

        def labels(self):
            key = (self.radius, self.thresh)
            if key not in self.cache:
                t = time.perf_counter()
                self.cache[key] = segment(self.img, self.radius, self.thresh)
                self.seg_ms = (time.perf_counter() - t) * 1000
                self.seg_info = f"整图分割 r={self.radius}: {self.seg_ms:.0f} ms，{int(self.cache[key].max())} 个区域"
            return self.cache[key]

        def click(self, x, y, other):
            if self.img is None:
                return
            h, w = self.img.shape
            if not (0 <= x < w and 0 <= y < h):
                return
            use_tb = self.rb_tb.isChecked() != other
            t = time.perf_counter()
            if use_tb:
                lab = self.labels()
                mask = lab == lab[y, x]
                name = f"trapped ball (r={self.radius})"
            else:
                if not binarize(self.img[y:y + 1, x:x + 1], self.thresh)[0, 0]:
                    self.info.setText("点在线上了，普通油漆桶没法从线上开始填")
                    return
                mask = plain_bucket(self.img, (x, y), self.thresh)
                name = "普通油漆桶"
            ms = (time.perf_counter() - t) * 1000
            color = self.rng.integers(80, 256, 3) if self.cb_rand.isChecked() else np.array([255, 140, 140])
            self.undo.append((self.fill_rgb.copy(), self.fill_a.copy()))
            self.undo = self.undo[-30:]
            self.fill_rgb[mask] = color
            self.fill_a[mask] = 1
            seg = getattr(self, "seg_info", "")
            self.info.setText(f"{name}\n点击 ({x}, {y})，填了 {int(mask.sum())} px，用时 {ms:.0f} ms\n"
                              f"占整张图 {100 * mask.mean():.1f}%（很大的话通常是漏了）\n{seg}")
            self.redraw()

        # ---- view
        def redraw(self):
            if self.img is None:
                return
            if self.view == "binary":
                free = binarize(self.img, self.thresh)
                rgb = np.where(free[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
            elif self.view == "segments":
                lab = self.labels()
                rgb = composite(self.img, random_colors(int(lab.max()) + 1)[lab], np.ones(lab.shape, np.uint8))
                self.info.setText(self.seg_info)
            else:
                rgb = composite(self.img, self.fill_rgb, self.fill_a)
            self.canvas.set_rgb(rgb)

        def set_view(self, k):
            self.view = k
            self.redraw()

        def set_radius(self, r):
            if r != self.radius:
                self.radius = r
                if self.view == "segments":
                    self.redraw()

        def set_thresh(self, t):
            if t != self.thresh:
                self.thresh = t
                self.redraw()

        def zoom(self, f):
            self.canvas.set_scale(self.canvas.scale * f)

        def fit(self):
            if self.img is None:
                return
            h, w = self.img.shape
            vw, vh = self.scroll.viewport().width() - 4, self.scroll.viewport().height() - 4
            self.canvas.set_scale(min(vw / w, vh / h, 1.0))
            self.redraw()

        # ---- buttons
        def open(self):
            p, _ = QFileDialog.getOpenFileName(self, "打开线稿", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
            if p:
                self.load(p)

        def clear(self):
            if self.img is None:
                return
            self.fill_rgb = np.zeros(self.img.shape + (3,), np.uint8)
            self.fill_a = np.zeros(self.img.shape, np.uint8)
            self.undo.clear()
            self.redraw()

        def do_undo(self):
            if self.undo:
                self.fill_rgb, self.fill_a = self.undo.pop()
                self.redraw()

        def save(self):
            if self.img is None:
                return
            p, _ = QFileDialog.getSaveFileName(self, "保存", "result.png", "PNG (*.png)")
            if p:
                save_rgb(p, self.canvas.rgb)

    app = QApplication(sys.argv)
    use_cjk_font(app)
    win = Win()
    win.show()
    if path:
        win.load(path)
    sys.exit(app.exec())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="line art image (black lines on white or on transparent)")
    ap.add_argument("--batch", metavar="OUT_DIR", help="no window; write binary/segment images to OUT_DIR")
    ap.add_argument("--radius", type=int, default=5, help="ball radius r; gaps narrower than 2r are closed (default 5)")
    ap.add_argument("--thresh", type=int, default=200, help="pixels darker than this are lines (default 200)")
    a = ap.parse_args()
    if a.batch:
        if not a.image:
            ap.error("--batch needs an image")
        batch(a.image, a.batch, a.radius, a.thresh)
    else:
        gui(a.image, a.radius, a.thresh)


if __name__ == "__main__":
    main()