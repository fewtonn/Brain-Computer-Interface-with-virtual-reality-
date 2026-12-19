"""Unified dark theme palette and Qt stylesheet helpers for the BCI Control Center."""


class Tema:
    BG = "#12161a"
    PAINEL = "#1a2026"
    BORDA = "#2b353f"
    TEXTO = "#e6e9ec"
    TEXTO_MUTED = "#8b96a1"
    ESQUERDA = "#ff5252"  # Red (Left arrow & cube)
    DIREITA = "#00bcd4"   # Cyan (Right arrow & cube)
    REPOUSO = "#ffc93c"   # Yellow (Center / Rest)
    OK = "#00e676"
    ALERTA = "#ff9800"
    ERRO = "#ff5252"
    NEUTRO = "#888888"


QSS_PAINEIS = f"""
QGroupBox {{
    background-color: {Tema.PAINEL};
    border: 1px solid {Tema.BORDA};
    border-radius: 6px;
    margin-top: 12px;
    font-weight: bold;
    color: {Tema.TEXTO};
    padding-top: 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: {Tema.DIREITA};
}}
QTabWidget::pane {{
    border: 1px solid {Tema.BORDA};
    background-color: {Tema.BG};
}}
QTabBar::tab {{
    background-color: {Tema.PAINEL};
    color: {Tema.TEXTO_MUTED};
    padding: 6px 14px;
    border: 1px solid {Tema.BORDA};
    border-bottom: none;
}}
QTabBar::tab:selected {{
    background-color: {Tema.BG};
    color: {Tema.DIREITA};
    font-weight: bold;
}}
"""


def estilo_status(cor: str) -> str:
    return f"color: {cor}; font-weight: bold;"


def aplicar_estilo_escuro(janela) -> None:
    """Apply the unified dark Qt stylesheet to a window or dialog."""
    qss = """
    QMainWindow, QDialog, QWidget {
        background-color: #12161a;
        color: #e6e9ec;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 12px;
    }
    QGroupBox {
        background-color: #1a2026;
        border: 1px solid #2b353f;
        border-radius: 7px;
        margin-top: 12px;
        padding-top: 10px;
        font-weight: bold;
        color: #e6e9ec;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: #00bcd4;
        background-color: transparent;
    }
    QPushButton {
        background-color: #242c35;
        border: 1px solid #36424f;
        border-radius: 5px;
        padding: 6px 10px;
        color: #ffffff;
        font-weight: 600;
    }
    QPushButton:hover {
        background-color: #2f3a46;
        border-color: #00bcd4;
    }
    QPushButton:pressed {
        background-color: #1b2229;
    }
    QPushButton:disabled {
        background-color: #181c20;
        color: #5c6670;
        border-color: #22282e;
    }
    QTabWidget::pane {
        border: 1px solid #2b353f;
        background-color: #12161a;
        border-radius: 5px;
    }
    QTabBar::tab {
        background: #1a2026;
        color: #8b96a1;
        padding: 8px 18px;
        border: 1px solid #2b353f;
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        margin-right: 2px;
        font-weight: bold;
    }
    QTabBar::tab:selected {
        background: #12161a;
        color: #00bcd4;
        border-bottom: 2px solid #00bcd4;
    }
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
        background-color: #14191e;
        border: 1px solid #323d49;
        border-radius: 4px;
        padding: 4px 6px;
        color: #e6e9ec;
    }
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
        border: 1px solid #00bcd4;
    }
    QScrollArea {
        border: none;
        background-color: transparent;
    }
    QScrollBar:vertical {
        background: #12161a;
        width: 8px;
        margin: 0px;
    }
    QScrollBar::handle:vertical {
        background: #2b353f;
        min-height: 20px;
        border-radius: 4px;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }
    QCheckBox, QRadioButton {
        color: #e6e9ec;
        spacing: 6px;
    }
    """
    janela.setStyleSheet(qss)
