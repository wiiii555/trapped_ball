"""Region painter: auto-segment line art, fix the regions by cutting / merging, click to fill.

    pip install PySide6 opencv-python-headless numpy scipy
    python region_painter.py [线稿.png | 工程.rpz]

Tools
  F  填色   left click: fill    right click: clear    Alt+click: pick colour
  C  切割   drag a line across regions to split them (it doesn't have to touch the lines exactly)
  M  合并   drag from one region over others: they merge into the first one
Other
  Tab           switch fill view / region view
  Ctrl+Z / Ctrl+Shift+Z (Ctrl+Y)   undo / redo
  Ctrl+wheel    zoom          middle-drag or Space+drag   pan
  Ctrl+S        save project
"""
import os
import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QFileDialog,
                               QFormLayout, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from region_map import RegionMap
from trapped_ball import load_line_art
from try_trapped_ball import use_cjk_font

TOOLS = {"fill": "填色 (F)", "cut": "切割 (C)", "merge": "合并 (M)"}


def save_image(path, arr):
    """RGB or RGBA numpy -> PNG (non-ASCII paths ok)."""
    if arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if ok:
        buf.tofile(path)


class Canvas(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.scale = 1.0
        self.stroke = []            # current cut/merge stroke, image coords
        self.hover_label = None
        self.hover_img = None       # (x0, y0, QImage) highlight of the hovered region
        self.pan_from = None
        self.space = False
        self.mouse = None           # where Qt says the pointer is (widget coords); the crosshair is drawn here
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        # The system cursor is hidden over the canvas and a crosshair is drawn at the
        # exact event position instead: with some cursor themes / display scaling the
        # system cursor image is drawn a few pixels away from where clicks land.
        self.setCursor(Qt.BlankCursor)

    # ---- buffers
    def reset(self):
        rm = self.win.rm
        self.line = np.ascontiguousarray(rm.line)
        h, w = self.line.shape
        self.line_q = QImage(self.line.data, w, h, w, QImage.Format_Grayscale8)
        self.views = {m: np.ascontiguousarray(rm.view_rgb(m)) for m in ("fill", "regions")}
        self.qviews = {m: QImage(v.data, w, h, 3 * w, QImage.Format_RGB888) for m, v in self.views.items()}
        self.hover_label = None
        self.hover_img = None
        self.set_scale(self.scale)

    def refresh(self):
        """Redraw only what the last engine operation changed."""
        rm = self.win.rm
        d = rm.dirty
        if d != "all":
            extra = rm.update_view_colors()          # neighbours that had to change view colour
            if extra is not None:
                d = extra if d is None else (
                    slice(min(d[0].start, extra[0].start), max(d[0].stop, extra[0].stop)),
                    slice(min(d[1].start, extra[1].start), max(d[1].stop, extra[1].stop)))
        if d == "all":
            self.reset()
        elif d is not None:
            for m, v in self.views.items():
                v[d] = rm.view_rgb(m, d)
            self._update_hover(force=True)
        rm.dirty = None
        self.update()

    def set_scale(self, s):
        self.scale = max(0.05, min(s, 16.0))
        h, w = self.line.shape
        self.setFixedSize(max(1, int(w * self.scale)), max(1, int(h * self.scale)))
        self.update()

    # ---- painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
        p.save()
        p.scale(self.scale, self.scale)
        p.drawImage(0, 0, self.qviews[self.win.view])
        p.setCompositionMode(QPainter.CompositionMode_Multiply)
        p.drawImage(0, 0, self.line_q)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        if self.hover_img is not None and not self.stroke:
            x0, y0, qi = self.hover_img
            p.drawImage(x0, y0, qi)
        p.restore()
        if len(self.stroke) > 1:
            tool = self.win.tool
            pen = QPen(QColor(230, 30, 30) if tool == "cut" else QColor(20, 160, 60))
            pen.setWidthF(2.0)
            if tool == "merge":
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            pts = [QPointF(x * self.scale, y * self.scale) for x, y in self.stroke]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        if self.mouse is not None and not self.space and self.pan_from is None:
            self._draw_crosshair(p)

    # ---- own cursor
    ARM, GAP = 10, 3

    def _draw_crosshair(self, p):
        x, y = self.mouse.x(), self.mouse.y()
        s = self.scale
        p.setRenderHint(QPainter.Antialiasing, False)
        if s >= 4:                      # outline the image pixel under the pointer
            px, py = int(x / s) * s, int(y / s) * s
            p.setPen(QPen(QColor(255, 255, 255), 1))
            p.drawRect(QRectF(px - 1, py - 1, s + 1, s + 1))
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawRect(QRectF(px, py, s - 1, s - 1))
        a, g = self.ARM, self.GAP
        segs = [(QPointF(x - a, y), QPointF(x - g, y)), (QPointF(x + g, y), QPointF(x + a, y)),
                (QPointF(x, y - a), QPointF(x, y - g)), (QPointF(x, y + g), QPointF(x, y + a))]
        for color, width in ((QColor(255, 255, 255), 3), (QColor(0, 0, 0), 1)):
            p.setPen(QPen(color, width))
            for a_, b_ in segs:
                p.drawLine(a_, b_)

    def _cursor_rect(self, pos):
        r = max(self.ARM + 3, int(self.scale) + 4)
        return QRectF(pos.x() - r, pos.y() - r, 2 * r, 2 * r).toAlignedRect()

    def _move_cursor(self, pos):
        old, self.mouse = self.mouse, QPointF(pos)
        if old is not None:
            self.update(self._cursor_rect(old))
        self.update(self._cursor_rect(self.mouse))

    def _update_hover(self, x=None, y=None, force=False):
        rm = self.win.rm
        if x is not None:
            lab = rm.label_at(x, y)
        else:
            lab = self.hover_label
        if lab == self.hover_label and not force:
            return
        self.hover_label = lab
        self.hover_img = None
        if lab is not None:
            bb = rm._bbox_of(lab)
            if bb is not None:
                m = rm.labels[bb] == lab
                over = np.zeros(m.shape + (4,), np.uint8)
                edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                over[m] = (255, 255, 255, 60)
                over[edge] = (20, 120, 255, 230)
                self._hover_buf = np.ascontiguousarray(over)
                hh, ww = m.shape
                qi = QImage(self._hover_buf.data, ww, hh, 4 * ww, QImage.Format_RGBA8888)
                self.hover_img = (bb[1].start, bb[0].start, qi)
        self.win.show_hover(lab)
        self.update()

    # ---- input
    def _img_xy(self, ev):
        return ev.position().x() / self.scale, ev.position().y() / self.scale

    def mousePressEvent(self, ev):
        self._move_cursor(ev.position())
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and self.space):
            self.pan_from = ev.globalPosition().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        x, y = self._img_xy(ev)
        tool = self.win.tool
        if tool == "fill":
            self.win.fill_click(int(x), int(y), ev.button(), ev.modifiers())
        elif ev.button() == Qt.LeftButton:
            self.stroke = [(x, y)]

    def mouseMoveEvent(self, ev):
        if self.pan_from is not None:
            cur = ev.globalPosition().toPoint()
            d = cur - self.pan_from
            self.pan_from = cur
            sa = self.win.scroll
            sa.horizontalScrollBar().setValue(sa.horizontalScrollBar().value() - d.x())
            sa.verticalScrollBar().setValue(sa.verticalScrollBar().value() - d.y())
            return
        self._move_cursor(ev.position())
        x, y = self._img_xy(ev)
        if self.stroke:
            self.stroke.append((x, y))
            self.update()
        else:
            self._update_hover(int(x), int(y))

    def mouseReleaseEvent(self, ev):
        if self.pan_from is not None:
            self.pan_from = None
            self.setCursor(Qt.OpenHandCursor if self.space else Qt.BlankCursor)
            self.update()
            return
        if self.stroke:
            pts, self.stroke = self.stroke, []
            # Screen: pixel i covers [i, i+1), centre i+0.5. The engine puts pixel
            # centres on whole numbers, so shift by half a pixel before handing over.
            self.win.stroke_done([(x - 0.5, y - 0.5) for x, y in pts])

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.ControlModifier:
            self.win.zoom(1.15 if ev.angleDelta().y() > 0 else 1 / 1.15, ev.position())
            ev.accept()
        else:
            ev.ignore()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Space and not ev.isAutoRepeat():
            self.space = True
            self.setCursor(Qt.OpenHandCursor)
        else:
            super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key_Space and not ev.isAutoRepeat():
            self.space = False
            self.setCursor(Qt.BlankCursor)
            self.update()
        else:
            super().keyReleaseEvent(ev)

    def leaveEvent(self, _):
        self.mouse = None
        self.hover_label = None
        self.hover_img = None
        self.win.show_hover(None)
        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Region Painter")
        self.rm = None
        self.path = None
        self.project_path = None
        self.tool = "fill"
        self.view = "fill"
        self.color = QColor(240, 140, 140)
        self.recent = []

        self.canvas = Canvas(self)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.canvas)
        self.scroll.setAlignment(Qt.AlignCenter)

        panel = QWidget()
        v = QVBoxLayout(panel)
        form = QFormLayout()
        v.addLayout(form)

        # tools
        trow = QHBoxLayout()
        self.tool_btns = {}
        grp = QButtonGroup(self)
        for key, text in TOOLS.items():
            b = QRadioButton(text)
            b.toggled.connect(lambda on, k=key: on and self.set_tool(k))
            grp.addButton(b)
            trow.addWidget(b)
            self.tool_btns[key] = b
        form.addRow("工具", trow)
        self.tool_help = QLabel()
        self.tool_help.setWordWrap(True)
        self.tool_help.setStyleSheet("color: #666;")
        form.addRow(self.tool_help)
        self.tool_btns["fill"].setChecked(True)

        # view
        vrow = QHBoxLayout()
        self.view_btns = {}
        vg = QButtonGroup(self)
        for key, text in (("fill", "填色"), ("regions", "区域")):
            b = QRadioButton(text)
            b.toggled.connect(lambda on, k=key: on and self.set_view(k))
            vg.addButton(b)
            vrow.addWidget(b)
            self.view_btns[key] = b
        self.view_btns["fill"].setChecked(True)
        vrow.addWidget(QLabel("(Tab 切换)"))
        form.addRow("显示", vrow)

        # colour
        self.color_btn = QPushButton()
        self.color_btn.setFixedHeight(28)
        self.color_btn.clicked.connect(self.pick_color_dialog)
        form.addRow("颜色", self.color_btn)
        self.recent_grid = QGridLayout()
        self.recent_grid.setSpacing(3)
        self.recent_grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        rw = QWidget()
        rw.setLayout(self.recent_grid)
        form.addRow("最近", rw)
        self._update_color_btn()

        # segmentation
        self.sl_r, self.lb_r = self._slider(form, "球半径 r", 1, 40, 5)
        self.sl_t, self.lb_t = self._slider(form, "二值化阈值", 30, 250, 200)
        self.cb_replay = QCheckBox("保留切割线")
        self.cb_replay.setChecked(True)
        rb = QPushButton("重新分割")
        rb.clicked.connect(self.resegment)
        row = QHBoxLayout()
        row.addWidget(self.cb_replay)
        row.addWidget(rb)
        form.addRow(row)

        # files
        grid = QGridLayout()
        for i, (text, fn) in enumerate((("打开线稿…", self.open_line), ("打开工程…", self.open_project),
                                        ("保存工程", self.save_project), ("工程另存为…", self.save_project_as),
                                        ("导出平涂 (透明PNG)…", self.export_flats), ("导出合成图…", self.export_comp),
                                        ("撤销", self.undo), ("重做", self.redo))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        v.addLayout(grid)

        self.hover_lab = QLabel()
        self.msg = QLabel("打开一张线稿开始")
        self.msg.setWordWrap(True)
        v.addWidget(self.hover_lab)
        v.addWidget(self.msg)
        v.addStretch(1)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.addWidget(self.scroll, 1)
        panel.setFixedWidth(380)
        lay.addWidget(panel)
        self.setCentralWidget(central)
        self.resize(1400, 900)

        for keys, fn in ((QKeySequence.Undo, self.undo), (QKeySequence.Redo, self.redo),
                         ("Ctrl+Y", self.redo), ("Ctrl+S", self.save_project),
                         ("F", lambda: self.tool_btns["fill"].setChecked(True)),
                         ("C", lambda: self.tool_btns["cut"].setChecked(True)),
                         ("M", lambda: self.tool_btns["merge"].setChecked(True)),
                         ("Tab", self.toggle_view)):
            QShortcut(QKeySequence(keys), self, activated=fn)
        self.set_tool("fill")

    def _slider(self, form, label, lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        lab = QLabel(str(val))
        lab.setFixedWidth(30)
        s.valueChanged.connect(lambda x: lab.setText(str(x)))
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(s, 1)
        h.addWidget(lab)
        form.addRow(label, w)
        return s, lab

    # ---------------------------------------------------------------- state
    def set_tool(self, k):
        self.tool = k
        self.tool_help.setText({
            "fill": "左键填色，右键取消填色，Alt+左键吸取颜色",
            "cut": "拖一条线穿过要分开的区域。两端不用碰到线稿，差一点会自动接上。切开后两块都保留原来的颜色。",
            "merge": "从一个区域拖到其他区域，经过的区域都并入起点区域（用起点的颜色）。",
        }[k])
        self.canvas.setCursor(Qt.BlankCursor)          # the canvas draws its own crosshair

    def set_view(self, k):
        self.view = k
        self.view_btns[k].setChecked(True)
        self.canvas.update()

    def toggle_view(self):
        self.set_view("regions" if self.view == "fill" else "fill")

    def _update_color_btn(self):
        c = self.color
        self.color_btn.setText(c.name())
        fg = "#000" if c.lightness() > 128 else "#fff"
        self.color_btn.setStyleSheet(f"background:{c.name()}; color:{fg};")

    def set_color(self, c):
        self.color = QColor(c)
        self._update_color_btn()

    def _remember_color(self, c):
        key = c.name()
        self.recent = [k for k in self.recent if k != key]
        self.recent.insert(0, key)
        self.recent = self.recent[:16]
        while self.recent_grid.count():
            w = self.recent_grid.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
        for i, name in enumerate(self.recent):
            b = QPushButton()
            b.setFixedSize(24, 24)
            b.setStyleSheet(f"background:{name}; border:1px solid #888;")
            b.setToolTip(name)
            b.clicked.connect(lambda _=False, n=name: self.set_color(n))
            self.recent_grid.addWidget(b, i // 8, i % 8)

    def show_hover(self, lab):
        if self.rm is None or lab is None:
            self.hover_lab.setText("")
            return
        if self.rm.filled[lab]:
            c = "#%02x%02x%02x" % tuple(int(v) for v in self.rm.col[lab])
            self.hover_lab.setText(f"区域 #{lab}　颜色 {c}")
        else:
            self.hover_lab.setText(f"区域 #{lab}　未填色")

    def say(self, text):
        self.msg.setText(text)

    # ---------------------------------------------------------------- actions
    def fill_click(self, x, y, button, mods):
        if self.rm is None:
            return
        if button == Qt.LeftButton and mods & Qt.AltModifier:
            c = self.rm.pick(x, y)
            if c:
                self.set_color(QColor(*c))
                self.say(f"吸取颜色 {self.color.name()}")
            return
        t = time.perf_counter()
        if button == Qt.LeftButton:
            c = self.color
            lab = self.rm.fill(x, y, (c.red(), c.green(), c.blue()))
            if lab is not None:
                self._remember_color(c)
        elif button == Qt.RightButton:
            lab = self.rm.clear_fill(x, y)
        else:
            return
        self.canvas.refresh()
        if lab is not None:
            self.say(f"{'填色' if button == Qt.LeftButton else '取消填色'} 区域 #{lab}（{(time.perf_counter() - t) * 1000:.0f} ms）")

    def stroke_done(self, pts):
        if self.rm is None or len(pts) < 2:
            return
        t = time.perf_counter()
        if self.tool == "cut":
            r = self.rm.cut(pts)
            if r["split"]:
                self.say(f"切开了 {r['split']} 个区域（{(time.perf_counter() - t) * 1000:.0f} ms）。"
                         "两块都保留原来的颜色，点一下改成需要的颜色。")
            else:
                self.say("没有切开：线的两端要到达线稿或区域边界附近"
                         f"（自动延伸最多 {2 * self.rm.radius + 3} px），或者没有穿过区域。")
        elif self.tool == "merge":
            n = self.rm.merge(pts)
            self.say(f"合并了 {n} 个区域" if n else "没有经过其他区域")
        self.canvas.refresh()

    def undo(self):
        if self.rm is not None and self.rm.undo():
            self.canvas.refresh()
            self.say("撤销")

    def redo(self):
        if self.rm is not None and self.rm.redo():
            self.canvas.refresh()
            self.say("重做")

    def resegment(self):
        if self.rm is None:
            return
        self.say("分割中…")
        QApplication.processEvents()
        t = time.perf_counter()
        self.rm.resegment(self.sl_r.value(), self.sl_t.value(), replay_cuts=self.cb_replay.isChecked())
        self.canvas.refresh()
        self.say(f"重新分割完成（{time.perf_counter() - t:.1f} s），{len(np.unique(self.rm.labels))} 个区域。"
                 "颜色按重叠面积沿用，合并需要重新做。可以撤销。")

    def zoom(self, f, anchor=None):
        sa = self.scroll
        old = self.canvas.scale
        self.canvas.set_scale(old * f)
        if anchor is not None:          # keep the point under the cursor in place
            k = self.canvas.scale / old
            hb, vb = sa.horizontalScrollBar(), sa.verticalScrollBar()
            hb.setValue(int(hb.value() + anchor.x() * (k - 1)))
            vb.setValue(int(vb.value() + anchor.y() * (k - 1)))

    def fit(self):
        h, w = self.rm.shape
        vw, vh = self.scroll.viewport().width() - 4, self.scroll.viewport().height() - 4
        self.canvas.set_scale(min(vw / w, vh / h, 1.0))

    # ---------------------------------------------------------------- files
    def open_path(self, p):
        if p.lower().endswith((".rpz", ".npz")):
            self._open_project(p)
        else:
            self._open_line(p)

    def open_line(self):
        p, _ = QFileDialog.getOpenFileName(self, "打开线稿", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if p:
            self._open_line(p)

    def _open_line(self, p):
        try:
            img = load_line_art(p)
        except ValueError as e:
            self.say(str(e))
            return
        self.say("分割中…")
        QApplication.processEvents()
        t = time.perf_counter()
        self.rm = RegionMap(img, self.sl_r.value(), self.sl_t.value())
        self.path, self.project_path = p, None
        self._after_load(f"分割完成（{time.perf_counter() - t:.1f} s），{int(self.rm.labels.max())} 个区域")

    def open_project(self):
        p, _ = QFileDialog.getOpenFileName(self, "打开工程", "", "Region project (*.rpz *.npz)")
        if p:
            self._open_project(p)

    def _open_project(self, p):
        try:
            self.rm = RegionMap.load(p)
        except Exception as e:
            self.say(f"打不开工程: {e}")
            return
        self.project_path, self.path = p, p
        self.sl_r.setValue(self.rm.radius)
        self.sl_t.setValue(self.rm.thresh)
        self._after_load("已打开工程")

    def _after_load(self, text):
        self.setWindowTitle(f"Region Painter — {os.path.basename(self.path)}")
        self.canvas.reset()
        self.fit()
        self.say(text)

    def save_project(self):
        if self.rm is None:
            return
        if not self.project_path:
            return self.save_project_as()
        self.rm.save(self.project_path)
        self.say(f"已保存 {os.path.basename(self.project_path)}")

    def save_project_as(self):
        if self.rm is None:
            return
        base = os.path.splitext(self.path or "project")[0] + ".rpz"
        p, _ = QFileDialog.getSaveFileName(self, "保存工程", base, "Region project (*.rpz)")
        if p:
            self.project_path = p
            self.save_project()

    def _export(self, suffix, arr):
        if self.rm is None:
            return
        base = os.path.splitext(self.path or "result")[0] + suffix
        p, _ = QFileDialog.getSaveFileName(self, "导出", base, "PNG (*.png)")
        if p:
            save_image(p, arr)
            self.say(f"已导出 {os.path.basename(p)}")

    def export_flats(self):
        self._export("_flats.png", self.rm.flats_rgba() if self.rm else None)

    def export_comp(self):
        self._export("_color.png", self.rm.composite_rgb() if self.rm else None)

    def pick_color_dialog(self):
        c = QColorDialog.getColor(self.color, self)
        if c.isValid():
            self.set_color(c)


def main():
    app = QApplication(sys.argv)
    use_cjk_font(app)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        win.open_path(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()