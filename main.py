"""Entry point for the Real-Time EEG Motor Imagery BCI & VR Control Center."""

import os
import sys

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from PyQt5.QtWidgets import QApplication

from src.gui.main_window import JanelaInicial


def main() -> int:
    app = QApplication(sys.argv)
    window = JanelaInicial()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
