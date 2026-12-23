"""Check whether the system cursor and Qt's mouse position line up.

    python cursor_check.py

Move the mouse around the window. A red crosshair is drawn exactly where Qt
says the pointer is. If the system arrow is NOT on the red crosshair, the
offset comes from the system / Qt setup, not from the painting tool.
The text shows the settings that usually cause it.
"""
import os
import sys

import PySide6
from PySide6.QtCore import QPointF, Qt, qVersion
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

ENV = ["QT_QPA_PLATFORM", "QT_SCALE_FACTOR", "QT_SCREEN_SCALE_FACTORS", "QT_AUTO_SCREEN_SCALE_FACTOR",
       "QT_ENABLE_HIGHDPI_SCALING", "QT_SCALE_FACTOR_ROUNDING_POLICY", "XDG_SESSION_TYPE",
       "GDK_SCALE", "XCURSOR_SIZE", "XCURSOR_THEME"]


class W(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("cursor check")
        self.setMouseTracking(True)
        self.pos_ = None
        self.glob = None
        self.resize(900, 650)

    def mouseMoveEvent(self, ev):
        self.pos_ = ev.position()
        self.glob = ev.globalPosition()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(250, 250, 250))
        # grid every 50 px, to see whether the offset changes across the window
        p.setPen(QPen(QColor(220, 220, 220), 1))
        for x in range(0, self.width(), 50):
            p.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 50):
            p.drawLine(0, y, self.width(), y)
        scr = self.screen()
        lines = [
            f"PySide6 {PySide6.__version__}   Qt {qVersion()}   platform: {QGuiApplication.platformName()}",
            f"screen: {scr.name()}   size {scr.size().width()}x{scr.size().height()}   "
            f"devicePixelRatio {self.devicePixelRatioF():.3f}   logical DPI {scr.logicalDotsPerInch():.1f}",
            "screens: " + ", ".join(f"{s.name()} x{s.devicePixelRatio():.2f}" for s in QGuiApplication.screens()),
        ] + [f"{k} = {os.environ[k]}" for k in ENV if k in os.environ]
        if self.pos_ is not None:
            c = QCursor.pos()
            lines.append(f"event pos (window): {self.pos_.x():.1f}, {self.pos_.y():.1f}   "
                         f"event pos (screen): {self.glob.x():.1f}, {self.glob.y():.1f}   "
                         f"QCursor.pos(): {c.x()}, {c.y()}")
        p.setPen(QColor(30, 30, 30))
        for i, t in enumerate(lines):
            p.drawText(12, 22 + 18 * i, t)
        if self.pos_ is not None:
            x, y = self.pos_.x(), self.pos_.y()
            p.setPen(QPen(QColor(230, 0, 0), 1))
            p.drawLine(QPointF(x - 30, y), QPointF(x + 30, y))
            p.drawLine(QPointF(x, y - 30), QPointF(x, y + 30))
            p.drawEllipse(QPointF(x, y), 4, 4)


app = QApplication(sys.argv)
w = W()
w.show()
sys.exit(app.exec())