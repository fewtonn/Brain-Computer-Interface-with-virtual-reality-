"""Custom PyQt5 neurofeedback and telemetry widgets for real-time BCI visualization."""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *

from src.gui.theme import Tema, estilo_status


# =============================================================================
# WIDGETS VISUAIS (VELOCÍMETRO, CUBO 1D, TELEMETRIA E VISOR)
# =============================================================================
class GaugeWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.current_angle = 0.0
        self.target_angle = 0.0
        self.probs = [0.0, 0.0, 0.0]
        self._relogio = QElapsedTimer()
        self._relogio.start()
        self.setMinimumSize(290, 140)
        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.timeout.connect(self.update_animation)
        self.anim_timer.start(30)

    def set_probabilities(self, prob_left, prob_right, prob_rest):
        self.target_angle = (prob_right * 60.0) + (prob_left * -60.0)
        self.probs = [prob_left, prob_right, prob_rest]

    def reset_position(self):
        self.current_angle = 0.0
        self.target_angle = 0.0
        self.probs = [0.0, 0.0, 0.0]
        self.update()

    def update_animation(self):
        dt_ms = self._relogio.restart()
        fator = 1.0 - (0.95 ** (dt_ms / 30.0)) if dt_ms > 0 else 0.05
        diff = self.target_angle - self.current_angle
        if abs(diff) > 0.1:
            self.current_angle += diff * fator
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        center_x, center_y = w / 2, h - 24
        radius = min(w / 2, h) - 26
        rect = QtCore.QRectF(center_x - radius, center_y - radius, radius * 2, radius * 2)

        painter.setPen(QPen(QColor(Tema.ESQUERDA), 14, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
        painter.drawArc(rect, 120 * 16, 60 * 16)
        painter.setPen(QPen(QColor(Tema.NEUTRO), 14, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
        painter.drawArc(rect, 60 * 16, 60 * 16)
        painter.setPen(QPen(QColor(Tema.DIREITA), 14, QtCore.Qt.SolidLine, QtCore.Qt.FlatCap))
        painter.drawArc(rect, 0 * 16, 60 * 16)

        painter.save()
        painter.translate(center_x, center_y)
        painter.rotate(self.current_angle)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QBrush(QColor(Tema.TEXTO)))
        poly = QPolygonF([QtCore.QPointF(-4, 0), QtCore.QPointF(4, 0), QtCore.QPointF(0, -radius + 5)])
        painter.drawPolygon(poly)
        painter.setBrush(QBrush(QColor(Tema.REPOUSO)))
        painter.drawEllipse(QtCore.QPointF(-4, -4), 8, 8)
        painter.restore()


class CubeFeedbackWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.center_x = 150
        self.current_x = 150
        self.target_direction = 0
        self.confianca = 1.0
        self.travado = False
        self.trava_automatica = False
        self.decisao_final = False
        self.retornando = False
        self._retorno_px_ms = 3.0 / 30.0

        self._speed_base_px_ms = 5.0 / 30.0
        self._decay_base_px_ms = 1.2 / 30.0

        self._relogio = QElapsedTimer()
        self._relogio.start()

        self.setMinimumSize(300, 140)

        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.timeout.connect(self.update_physics)
        self.anim_timer.start(30)

    def reset_position(self):
        self.current_x = self.center_x
        self.target_direction = 0
        self.confianca = 1.0
        self.travado = False
        self.decisao_final = False
        self.retornando = False
        self.update()

    def retornar_ao_centro(self):
        """Repouso: destrava e leva o cubo suavemente ao centro; ignora set_decision até o próximo reset_position."""
        self.retornando = True
        self.decisao_final = False
        self.travado = False
        self.target_direction = 0
        self.confianca = 1.0

    def forcar_decisao(self, decision, confianca=1.0):
        """Aplica a decisão final (TTA/Fecho): aponta para a classe decidida e ignora oscilações posteriores."""
        self.decisao_final = True
        self.retornando = False
        self.travado = False
        self.confianca = max(0.0, min(1.0, confianca))
        self.target_direction = -1 if decision == "ESQUERDA" else (1 if decision == "DIREITA" else 0)

    def set_decision(self, decision, confianca=1.0):
        if self.travado or self.decisao_final or self.retornando:
            return

        self.confianca = max(0.0, min(1.0, confianca))
        if decision == "ESQUERDA":
            self.target_direction = -1
        elif decision == "DIREITA":
            self.target_direction = 1
        else:
            self.target_direction = 0

    def update_physics(self):
        if self.travado:
            self.update()
            return

        dt_ms = min(self._relogio.restart(), 100)
        speed = self._speed_base_px_ms * dt_ms * (0.4 + 0.6 * self.confianca)
        decay = (self._retorno_px_ms if self.retornando else self._decay_base_px_ms) * dt_ms

        if self.target_direction == -1:
            self.current_x -= speed
        elif self.target_direction == 1:
            self.current_x += speed
        else:
            if self.current_x > self.center_x + decay:
                self.current_x -= decay
            elif self.current_x < self.center_x - decay:
                self.current_x += decay
            else:
                self.current_x = self.center_x

        self.current_x = max(20.0, min(280.0, self.current_x))

        if (self.current_x <= 20.0 or self.current_x >= 280.0) and (self.trava_automatica or self.decisao_final):
            self.travado = True

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        esc = max(0.1, min(self.width() / 300.0, self.height() / 140.0))
        painter.translate((self.width() - 300 * esc) / 2.0, (self.height() - 140 * esc) / 2.0)
        painter.scale(esc, esc)
        w, h = 300, 140

        painter.setPen(QPen(QColor(Tema.BORDA), 4))
        painter.drawLine(20, h // 2, w - 20, h // 2)

        painter.setPen(QPen(QColor(Tema.TEXTO), 2))
        painter.drawLine(w // 2, h // 2 - 15, w // 2, h // 2 + 15)

        painter.setPen(QtCore.Qt.NoPen)
        if self.current_x < self.center_x - 15:
            painter.setBrush(QBrush(QColor(Tema.ESQUERDA)))
        elif self.current_x > self.center_x + 15:
            painter.setBrush(QBrush(QColor(Tema.DIREITA)))
        else:
            painter.setBrush(QBrush(QColor(Tema.REPOUSO)))

        painter.drawRoundedRect(int(self.current_x - 15), h // 2 - 15, 30, 30, 5, 5)


class TelemetryWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 180)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.lbl_explicacao = QLabel("🔍 PREDIÇÕES DA AÇÃO (Janela Deslizante):")
        self.lbl_explicacao.setStyleSheet(f"color: {Tema.DIREITA}; font-weight: bold; font-size: 11px;")
        self.lbl_log = QLabel("[ Aguardando... ]")
        self.lbl_log.setWordWrap(True)
        self.lbl_wma = QLabel("Média Ponderada (WMA): --")
        self.lbl_diagnostico = QLabel("Janelas descartadas (IA ocupada): 0")

        for lbl in [self.lbl_explicacao, self.lbl_log, self.lbl_wma, self.lbl_diagnostico]:
            lbl.setStyleSheet(
                lbl.styleSheet()
                + f"font-family: Consolas, monospace; background-color: {Tema.PAINEL}; color: {Tema.TEXTO}; padding: 4px; border-radius: 4px;"
            )
            layout.addWidget(lbl)

        self.lista_trials = QListWidget()
        self.lista_trials.setStyleSheet(
            f"background-color: {Tema.BG}; border: 1px solid {Tema.BORDA}; color: {Tema.TEXTO}; font-family: Consolas; font-size: 11px;"
        )
        layout.addWidget(self.lista_trials)

    def update_telemetry(self, log_lista, wma_prob, nomes_classes, epocas_puladas=0):
        log_str = " ➔ ".join(log_lista) if log_lista else "[ Vazio ]"
        self.lbl_log.setText(f"Sequência RAW: {log_str}")

        if wma_prob and nomes_classes:
            wma_str = " | ".join([f"{nomes_classes[i][:3].upper()}: {p*100:02.0f}%" for i, p in enumerate(wma_prob) if i < len(nomes_classes)])
            self.lbl_wma.setText(f"WMA Atual: [{wma_str}]")
        else:
            self.lbl_wma.setText("WMA Atual: --")

        cor_diag = Tema.ALERTA if epocas_puladas > 0 else Tema.OK
        self.lbl_diagnostico.setText(f"Janelas descartadas (IA ocupada): {epocas_puladas}")
        self.lbl_diagnostico.setStyleSheet(
            f"font-family: Consolas, monospace; background-color: {Tema.PAINEL}; color: {cor_diag}; padding: 4px; border-radius: 4px; font-weight: bold;"
        )

    def log_trial(self, texto, cor):
        item = QListWidgetItem(texto)
        item.setForeground(QColor(cor))
        self.lista_trials.addItem(item)
        self.lista_trials.scrollToBottom()


class VisorEstimulo(QWidget):
    def __init__(self):
        super().__init__()
        self.caminho_imagem = ""
        self.cor_cruz = "white"
        self.tamanho_icone = 250
        self.rotacao = 0
        self.cor_seta = None
        self.pixmap_atual = None

    def set_estimulo(self, caminho_img, tamanho, cor_cruz="white", rotacao=0, cor_seta=None):
        self.caminho_imagem = caminho_img
        self.tamanho_icone = tamanho
        self.cor_cruz = cor_cruz
        self.rotacao = rotacao
        self.cor_seta = cor_seta

        if caminho_img:
            pasta_do_script = os.path.dirname(os.path.abspath(__file__))
            caminho_absoluto = os.path.join(pasta_do_script, caminho_img)
            self.pixmap_atual = QPixmap(caminho_absoluto) if os.path.exists(caminho_absoluto) else None
        else:
            self.pixmap_atual = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w // 2, h // 2
        esc = max(0.5, min(w, h) / 300.0)
        tam_icone = max(10, int(self.tamanho_icone * esc))

        if self.pixmap_atual and not self.pixmap_atual.isNull():
            pix_scaled = self.pixmap_atual.scaled(
                tam_icone, tam_icone,
                QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
            )

            if self.rotacao != 0:
                transform = QTransform().rotate(self.rotacao)
                pix_scaled = pix_scaled.transformed(transform, QtCore.Qt.SmoothTransformation)

            if self.cor_seta:
                tinted = QPixmap(pix_scaled.size())
                tinted.fill(QtCore.Qt.transparent)
                p = QPainter(tinted)
                p.drawPixmap(0, 0, pix_scaled)
                p.setCompositionMode(QPainter.CompositionMode_SourceIn)
                p.fillRect(tinted.rect(), QColor(self.cor_seta))
                p.end()
                pix_scaled = tinted

            px = cx - pix_scaled.width() // 2
            py = cy - pix_scaled.height() // 2
            painter.drawPixmap(px, py, pix_scaled)

        elif self.caminho_imagem and self.tamanho_icone > 0:
            painter.save()
            painter.translate(cx, cy)
            if "repouso" in self.caminho_imagem.lower():
                painter.setPen(QPen(QColor(Tema.REPOUSO), max(4, int(6 * esc))))
                painter.setBrush(QtCore.Qt.NoBrush)
                r = int(tam_icone * 0.35)
                painter.drawEllipse(QtCore.QPointF(0, 0), r, r)
            else:
                if self.rotacao != 0:
                    painter.rotate(self.rotacao)
                cor_desenho = QColor(self.cor_seta) if self.cor_seta else QColor(Tema.DIREITA)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QBrush(cor_desenho))
                s = tam_icone * 0.45
                seta_poly = QPolygonF([
                    QtCore.QPointF(-s, -s * 0.35),
                    QtCore.QPointF(s * 0.15, -s * 0.35),
                    QtCore.QPointF(s * 0.15, -s * 0.75),
                    QtCore.QPointF(s, 0),
                    QtCore.QPointF(s * 0.15, s * 0.75),
                    QtCore.QPointF(s * 0.15, s * 0.35),
                    QtCore.QPointF(-s, s * 0.35),
                ])
                painter.drawPolygon(seta_poly)
            painter.restore()

        painter.setPen(QPen(QColor(self.cor_cruz), max(2, int(3 * esc)), QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        L = int(20 * esc)
        painter.drawLine(cx - L, cy, cx + L, cy)
        painter.drawLine(cx, cy - L, cx, cy + L)


