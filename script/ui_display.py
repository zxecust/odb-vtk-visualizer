"""两个 Qt 界面共用的屏幕缩放和字体设置。"""
from pathlib import Path

from PyQt5 import QtCore, QtGui


FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def configure_high_dpi():
    """在创建 QApplication 前保留每块屏幕的实际缩放比例。"""
    Qt = QtCore.Qt
    QtGui.QGuiApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QtGui.QGuiApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )


def install_application_fonts(app):
    """从内存注册字体，避免 Windows 上按路径加载 OTF 失败。"""
    database = QtGui.QFontDatabase()
    families = {}
    for style in ("Regular", "Medium", "Bold"):
        try:
            data = (FONT_DIR / f"NotoSansCJKsc-{style}.otf").read_bytes()
        except OSError:
            continue
        font_id = database.addApplicationFontFromData(data)
        if font_id >= 0:
            names = database.applicationFontFamilies(font_id)
            if names:
                families[style] = names[0]

    font = app.font()
    if "Medium" in families:
        font.setFamily(families["Medium"])
        font.setWeight(QtGui.QFont.Medium)
    elif "Regular" in families:
        font.setFamily(families["Regular"])
    elif "Microsoft YaHei UI" in database.families():
        font.setFamily("Microsoft YaHei UI")
    if 0 < font.pointSizeF() < 10:
        font.setPointSize(10)
    app.setFont(font)
