"""Main PyQt5 BCI Control Center window integrating DSP, LSL, AI inference, and Unity VR."""

from datetime import datetime
import json
import os
import queue
import random
from random import choice
import shutil
import sys
import threading
import time as time_module
from time import sleep, time

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from scipy.fft import fft, rfft
from scipy.signal import butter, filtfilt, resample, sosfilt, sosfilt_zi
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import UNITY_ZMQ_PORT as PORTA_UNITY
from src.acquisition import Aquisicao, SINONIMOS_ELETRODOS
from src.edf_export import salvar_edf_mais, sanitizar_marcacoes
from src.gui.dialogs import DialogoFimSessao, DialogoSelecaoCanaisIA
from src.gui.paradigm import JanelaConfiguracaoParadigma, JanelaExecucaoParadigma
from src.gui.theme import QSS_PAINEIS, Tema, aplicar_estilo_escuro, estilo_status
from src.gui.widgets import CubeFeedbackWidget, GaugeWidget, TelemetryWidget, VisorEstimulo
from src.inference_worker import WorkerIA
from src.preprocessing import (
    aplicar_filtro_bandpass_seguro,
    extrair_janelas_cue_locked,
    normalizar_zscore_2d,
)
from src.unity_sender import UnitySenderSeguro

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

try:
    from tensorflow.keras.models import clone_model, load_model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical
    usar_modelo = True
except ImportError:
    try:
        from keras.models import clone_model, load_model
        from keras.optimizers import Adam
        from keras.utils import to_categorical
        usar_modelo = True
    except ImportError:
        load_model = None
        clone_model = None
        Adam = None
        to_categorical = None
        usar_modelo = False


# =============================================================================
# JANELA PRINCIPAL (HUB UNIFICADO - COM JANELINHA DE FILTRAGEM, CAR E UNITY VR)
# =============================================================================
class JanelaInicial(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1360, 880)
        self.setWindowTitle('BCI Control Center - Integração DSP (CAR + Filtro Dinâmico) + Unity VR')
        aplicar_estilo_escuro(self)
        self.setStyleSheet(self.styleSheet() + QSS_PAINEIS)

        self.unity = None
        self.inlet = None
        self.model = None
        self.caminho_modelo_carregado = "Nenhum"
        self.pesos_iniciais_modelo = None
        self.worker_ia = None
        self.dados_arquivo = None
        self.ponteiro_arquivo = 0

        self.canais_ia_default = [
            'Fp1', 'F7', 'F3', 'T3', 'C3', 'T5', 'P3', 'O1',
            'Fp2', 'F4', 'F8', 'C4', 'T4', 'P4', 'T6', 'O2'
        ]
        self.canais_ia = self.canais_ia_default.copy()
        self.canais_base = self.canais_ia_default.copy()

        self.n_channels = 16
        self.canais = self.canais_base[:self.n_channels]

        self.x_size = 5000
        self.len_data = 5000
        self.ptr_visual = 0

        self.filtro_lowcut = 0.5
        self.filtro_highcut = 30.0
        self.filtro_ordem = 4

        self.salvar_dados = True
        self.dados_guardados = []
        self.marcacoes = []
        self.historico_trials_real = []
        self.buffer_dados_treino = []
        self.buffer_labels_treino = []
        self.buffer_grupos_treino = []
        self.buffer_dados_teste = []
        self.buffer_labels_teste = []
        self.preds_online_teste = []

        self.cofre_janelas_ia = {}
        self.preds_janelas_cofre = {}
        self.cofre_epocas_estendidas_1_3 = {}
        self.cofre_baseline_repouso = []

        self.ocorreu_transfer_learning = False
        self.paradigma_win = None
        self.timer_largada = None
        self._relogio_estado_acao = QElapsedTimer()
        self.decisao_cue = None
        self.feedback_congelado = False
        self.feedback_repouso = False
        self.cue_amostra_ref = 0

        self.historico_probs = []
        self.trial_predicts_log = []
        self.gravador_trial_preds = []
        self.gravador_trial_probs = []

        # Controle físico contínuo das mãos (0.0 = 100% Aberta/Repouso | 1.0 = 100% Fechada)
        self.fechamento_atual_esq = 0.0
        self.fechamento_atual_dir = 0.0
        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        self._confianca_acao_atual = 0.6
        self._vencedor_aguardando_100 = None
        self._ultimo_envio_unity = (None, None)

        self.current_data_visual = np.zeros((self.x_size, self.n_channels))
        self.fs = 200.0
        self.escala_visual = 200
        self.escala_auto = False
        self.fft_smooth_factor = 0.0
        self.fft_buffer_history = np.zeros((self.n_channels, self.x_size // 2))
        self._frame_counter = 0
        self._sim_sample_idx = 0
        self.aviso_reref_atual = "CAR (Média Comum de Todos os Canais) [ATIVO]"

        self.aquisicao = Aquisicao(
            len_data=self.len_data,
            num_canais=self.n_channels,
            xlim_FFT=self.x_size // 2,
            smooth_factor=self.fft_smooth_factor
        )
        self.aquisicao.fs = self.fs

        self.centralwidget = QWidget(self)
        self.setCentralWidget(self.centralwidget)
        self.main_layout = QHBoxLayout(self.centralwidget)

        self.panel_left = QFrame()
        self.panel_left.setFixedWidth(410)
        self.layout_left = QVBoxLayout(self.panel_left)
        self.setup_painel_esquerdo()
        self.main_layout.addWidget(self.panel_left)

        self.panel_right = QWidget()
        self.layout_right = QVBoxLayout(self.panel_right)
        self.tabs_graficos = QTabWidget()
        self.setup_tabs_graficos()
        self.layout_right.addWidget(self.tabs_graficos)
        self.main_layout.addWidget(self.panel_right, 1)

        self.mudar_numero_canais(self.n_channels)
        self._atualizar_barra_dsp()

        self.chk_filtro_bandpass.stateChanged.connect(self._sincronizar_checkbox_filtro_esquerda)
        self.combo_referencia.currentIndexChanged.connect(self._sincronizar_combo_ref_esquerda)

        self.timer_plot = QtCore.QTimer(self)
        self.timer_plot.timeout.connect(self.update_loop_continuo)
        self.timer_plot.start(40)

        # Interpolador suave das mãos para o Unity VR (30 ms = ~33 FPS)
        self._relogio_anim_maos = QElapsedTimer()
        self._relogio_anim_maos.start()
        self.timer_anim_maos = QtCore.QTimer(self)
        self.timer_anim_maos.timeout.connect(self._atualizar_animacao_maos)
        self.timer_anim_maos.start(30)

        self.timer_unity_ping = QtCore.QTimer(self)
        self.timer_unity_ping.timeout.connect(self._enviar_ping_unity)
        self.timer_unity_ping.start(2000)

    def _enviar_ping_unity(self):
        if self.unity is not None:
            try:
                self.unity.send("CONNECTED")
            except Exception:
                pass

    def _enviar_pesos_unity(self, forcar=False):
        if self.unity is None:
            return

        esq = float(np.clip(self.fechamento_atual_esq, 0.0, 1.0))
        dir_ = float(np.clip(self.fechamento_atual_dir, 0.0, 1.0))

        if hasattr(self, 'chk_unity_inverter_maos') and self.chk_unity_inverter_maos.isChecked():
            esq, dir_ = dir_, esq

        if hasattr(self, 'chk_unity_1_aberta') and self.chk_unity_1_aberta.isChecked():
            w1, w2 = 1.0 - esq, 1.0 - dir_
        else:
            w1, w2 = esq, dir_

        u1, u2 = self._ultimo_envio_unity
        if forcar or u1 is None or abs(w1 - u1) > 1e-4 or abs(w2 - u2) > 1e-4:
            self._ultimo_envio_unity = (w1, w2)
            self.unity.send(f"HAND_WEIGHTS:{w1:.4f},{w2:.4f}")

    def _ao_mudar_estado_paradigma(self, novo_estado):
        if novo_estado in ("AVISO", "REPOUSO", "PAUSA_TECNICA", "CONCLUIDO", "STANDBY"):
            self._vencedor_aguardando_100 = None
            self.feedback_congelado = False
            self.fechamento_alvo_esq = 0.0
            self.fechamento_alvo_dir = 0.0
            if novo_estado == "REPOUSO":
                self.feedback_repouso = True
                self.gauge.reset_position()

    def _liberar_para_repouso(self):
        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        if self.paradigma_win is not None and self.paradigma_win.isVisible():
            if self.paradigma_win.estado_atual == "FEEDBACK_FINAL":
                self.paradigma_win.iniciar_repouso_pos_feedback()

    def _atualizar_animacao_maos(self):
        dt_ms = min(self._relogio_anim_maos.restart(), 100)
        if dt_ms <= 0:
            return
        dt_s = dt_ms / 1000.0

        estado = getattr(self.paradigma_win, 'estado_atual', 'STANDBY') if self.paradigma_win else 'STANDBY'

        if estado == "ACAO":
            # Fecha de forma progressiva e constante (~1.2s a 1.4s); relaxa devagar para não oscilar
            vel_fechar = 0.48 + 0.45 * float(getattr(self, '_confianca_acao_atual', 0.6))
            ambas_neutras = (self.fechamento_alvo_esq == 0.0 and self.fechamento_alvo_dir == 0.0)
            vel_abrir = 0.18 if ambas_neutras else 0.90
        elif estado == "FEEDBACK_FINAL":
            # Completa o fechamento restante até 100% de forma gradual (~250-400 ms), sem tranco
            vel_fechar = 2.40
            vel_abrir = 2.20
        else:
            # Em REPOUSO / AVISO: abre suavemente de 100% fechada até 0% (totalmente aberta)
            vel_fechar = 1.50
            vel_abrir = 2.20

        diff_e = self.fechamento_alvo_esq - self.fechamento_atual_esq
        if diff_e > 0:
            self.fechamento_atual_esq = min(self.fechamento_alvo_esq, self.fechamento_atual_esq + vel_fechar * dt_s)
        elif diff_e < 0:
            self.fechamento_atual_esq = max(self.fechamento_alvo_esq, self.fechamento_atual_esq - vel_abrir * dt_s)

        diff_d = self.fechamento_alvo_dir - self.fechamento_atual_dir
        if diff_d > 0:
            self.fechamento_atual_dir = min(self.fechamento_alvo_dir, self.fechamento_atual_dir + vel_fechar * dt_s)
        elif diff_d < 0:
            self.fechamento_atual_dir = max(self.fechamento_alvo_dir, self.fechamento_atual_dir - vel_abrir * dt_s)

        self._enviar_pesos_unity(forcar=False)

        # Em FEEDBACK_FINAL, só dispara a contagem de 500 ms DEPOIS que a mão atingiu 100% fechada
        if estado == "FEEDBACK_FINAL" and self._vencedor_aguardando_100 is not None:
            pronto = False
            if self._vencedor_aguardando_100 == "ESQUERDA" and self.fechamento_atual_esq >= 0.995 and self.fechamento_atual_dir <= 0.02:
                self.fechamento_atual_esq = 1.0
                self.fechamento_atual_dir = 0.0
                pronto = True
            elif self._vencedor_aguardando_100 == "DIREITA" and self.fechamento_atual_dir >= 0.995 and self.fechamento_atual_esq <= 0.02:
                self.fechamento_atual_dir = 1.0
                self.fechamento_atual_esq = 0.0
                pronto = True
            elif self._vencedor_aguardando_100 == "REPOUSO" and self.fechamento_atual_esq <= 0.01 and self.fechamento_atual_dir <= 0.01:
                self.fechamento_atual_esq = 0.0
                self.fechamento_atual_dir = 0.0
                pronto = True

            if pronto:
                vencedor_travado = self._vencedor_aguardando_100
                self._vencedor_aguardando_100 = None
                self._enviar_pesos_unity(forcar=True)
                print(f"[UNITY 100% FECHADA] {vencedor_travado} atingiu 100% -> segurando 500 ms antes de abrir no REPOUSO.")
                QtCore.QTimer.singleShot(500, self._liberar_para_repouso)

    def setup_painel_esquerdo(self):
        lbl_titulo = QLabel("PAINEL DE CONTROLE BCI")
        lbl_titulo.setFont(QtGui.QFont("Segoe UI", 14, QtGui.QFont.Bold))
        lbl_titulo.setAlignment(QtCore.Qt.AlignCenter)
        self.layout_left.addWidget(lbl_titulo)

        self.tabs_controles = QTabWidget()
        self.tab_config = QWidget()
        layout_config = QVBoxLayout(self.tab_config)

        group_conn = QGroupBox("Módulos & IA")
        form_conn = QFormLayout()

        self.lbl_placa = QLabel("Desconectado")
        self.lbl_placa.setStyleSheet(estilo_status(Tema.ERRO))
        self.lbl_unity = QLabel("Desconectado")
        self.lbl_unity.setStyleSheet(estilo_status(Tema.ERRO))
        self.modelo_infos = QLabel("Nenhum")
        self.modelo_infos.setStyleSheet(estilo_status(Tema.TEXTO_MUTED))

        self.combo_protocolo = QComboBox()
        self.combo_protocolo.addItems(["LSL", "UDP (OpenBCI)", "TCP (Curry)"])
        self.combo_protocolo.setStyleSheet("font-weight: bold; color: #00bcd4;")

        form_conn.addRow("Placa:", self.lbl_placa)
        form_conn.addRow("Protocolo:", self.combo_protocolo)
        form_conn.addRow("Unity VR:", self.lbl_unity)
        form_conn.addRow("Modelo IA:", self.modelo_infos)

        self.combo_tipo_modelo = QComboBox()
        self.combo_tipo_modelo.addItems(["Multiclasse (Softmax)", "Binário (Sigmoid - 1 Saída)"])
        self.combo_tipo_modelo.setCurrentIndex(1)
        form_conn.addRow("Tipo IA:", self.combo_tipo_modelo)

        self.chk_unity_1_aberta = QCheckBox("Unity: 1.0 = Mão Aberta / 0.0 = Fechada")
        self.chk_unity_1_aberta.setChecked(True)
        self.chk_unity_1_aberta.setToolTip(
            "Marcado: envia 1.0 para mão aberta (repouso) e 0.0 para 100% fechada.\n"
            "Desmarcado: envia 0.0 para mão aberta (repouso) e 1.0 para 100% fechada."
        )
        self.chk_unity_1_aberta.toggled.connect(lambda _: self._enviar_pesos_unity(forcar=True))
        form_conn.addRow("Escala VR:", self.chk_unity_1_aberta)

        self.chk_unity_inverter_maos = QCheckBox("Inverter Mão Esq. ⇄ Dir. no VR")
        self.chk_unity_inverter_maos.setChecked(False)
        self.chk_unity_inverter_maos.setToolTip("Marque caso o comando da mão esquerda esteja fechando a mão direita no VR.")
        self.chk_unity_inverter_maos.toggled.connect(lambda _: self._enviar_pesos_unity(forcar=True))
        form_conn.addRow("Lados VR:", self.chk_unity_inverter_maos)

        group_conn.setLayout(form_conn)
        layout_config.addWidget(group_conn)

        row_botoes = QHBoxLayout()
        self.btn_placa = QPushButton("📡 Conectar Placa")
        self.btn_placa.clicked.connect(self.conectar_placa)
        self.btn_unity = QPushButton("🎮 Unity VR")
        self.btn_unity.clicked.connect(self.conectar_Unity)
        self.btn_modelo = QPushButton("🤖 Modelo H5")
        self.btn_modelo.clicked.connect(self.abrir_modelo)
        row_botoes.addWidget(self.btn_placa)
        row_botoes.addWidget(self.btn_unity)
        row_botoes.addWidget(self.btn_modelo)
        layout_config.addLayout(row_botoes)

        group_classes = QGroupBox("Mapeamento de Classes (Alinhado ao Treino)")
        layout_classes = QVBoxLayout()
        self.form_classes = QFormLayout()
        self.lista_lineedits = []

        self.add_class_ui("Mão Esquerda")
        self.add_class_ui("Mão Direita")
        self.add_class_ui("Repouso")

        layout_classes.addLayout(self.form_classes)
        self.btn_add_classe = QPushButton("+ Adicionar Classe")
        self.btn_add_classe.clicked.connect(lambda: self.add_class_ui("Nova Classe"))
        layout_classes.addWidget(self.btn_add_classe)
        group_classes.setLayout(layout_classes)
        layout_config.addWidget(group_classes)

        group_shape = QGroupBox("Configuração de Hardware, Filtro e IA")
        form_shape = QFormLayout()

        self.spin_fs = QSpinBox()
        self.spin_fs.setRange(1, 10000)
        self.spin_fs.setValue(200)
        self.spin_fs.setSuffix(" Hz (Equipamento)")
        self.spin_fs.valueChanged.connect(self._atualizar_fs_aquisicao)

        self.spin_fs_modelo = QSpinBox()
        self.spin_fs_modelo.setRange(1, 10000)
        self.spin_fs_modelo.setValue(200)
        self.spin_fs_modelo.setSuffix(" Hz (Modelo IA)")

        self.spin_shape_time = QSpinBox()
        self.spin_shape_time.setRange(10, 5000)
        self.spin_shape_time.setValue(200)
        self.spin_shape_time.setSuffix(" pts (Tamanho IA)")

        self.spin_shape_ch = QSpinBox()
        self.spin_shape_ch.setRange(1, 128)
        self.spin_shape_ch.setValue(16)
        self.spin_shape_ch.setSuffix(" ch (Display)")
        self.spin_shape_ch.valueChanged.connect(self.mudar_numero_canais)

        self.chk_filtro_bandpass = QCheckBox("Ativar Filtro Passa-Banda (0.5–30.0 Hz)")
        self.chk_filtro_bandpass.setChecked(True)
        self.chk_filtro_bandpass.setStyleSheet(f"color: {Tema.OK}; font-weight: bold;")

        self.combo_mapa_txt = QComboBox()
        self.combo_mapa_txt.addItems([
            "Mapeamento Automático (Nativo LSL)",
            "OpenBCI (Forçar mapa_openbci_16.txt)",
            "Curry 64 (Forçar mapa_curry_64.txt)"
        ])

        self.btn_canais_ia = QPushButton("🧠 Canais Específicos para a IA")
        self.btn_canais_ia.setStyleSheet("background-color: #3f51b5; font-weight: bold;")
        self.btn_canais_ia.clicked.connect(self.abrir_selecao_canais_ia)

        self.combo_referencia = QComboBox()
        self.combo_referencia.addItems([
            "Nenhuma (Manter original da Placa)",
            "Nihon Kohden (0.55 * [C3 + C4])",
            "Média Bipolar (0.50 * [C3 + C4])",
            "CAR (Média Comum de Todos os Canais)",
            "Referência em Cz (Subtrair Cz de todos)",
            "Mastoide / Auricular (0.50 * [M1/A1 + M2/A2])"
        ])
        self.combo_referencia.setCurrentIndex(3)

        form_shape.addRow("Amostragem LSL:", self.spin_fs)
        form_shape.addRow("Amostragem IA:", self.spin_fs_modelo)
        form_shape.addRow("Shape Time (IA):", self.spin_shape_time)
        form_shape.addRow("Canais Display:", self.spin_shape_ch)
        form_shape.addRow("Filtro EEG:", self.chk_filtro_bandpass)
        form_shape.addRow("Mapeamento LSL:", self.combo_mapa_txt)
        form_shape.addRow("Alimentar Modelo:", self.btn_canais_ia)
        form_shape.addRow("Re-referência:", self.combo_referencia)

        group_shape.setLayout(form_shape)
        layout_config.addWidget(group_shape)

        group_fonte = QGroupBox("Fonte de Dados")
        layout_fonte = QVBoxLayout()
        self.radio_placa = QRadioButton("Placa (Tempo Real)")
        self.radio_placa.setChecked(True)
        self.radio_csv = QRadioButton("Playback Offline (Arquivo CSV)")
        self.radio_sim = QRadioButton("Sintético (Ondas 3Hz + 10Hz + 20Hz + 55Hz)")

        self.btn_abrir_csv = QPushButton("📂 Abrir CSV...")
        self.btn_abrir_csv.setEnabled(False)
        self.btn_abrir_csv.clicked.connect(self.abrir_arquivo_csv)
        self.radio_csv.toggled.connect(lambda state: self.btn_abrir_csv.setEnabled(state))

        layout_fonte.addWidget(self.radio_placa)
        layout_fonte.addWidget(self.radio_csv)
        layout_fonte.addWidget(self.btn_abrir_csv)
        layout_fonte.addWidget(self.radio_sim)
        group_fonte.setLayout(layout_fonte)
        layout_config.addWidget(group_fonte)

        layout_config.addStretch()
        self.tabs_controles.addTab(self.tab_config, "Configurações")

        self.tab_experimento = QWidget()
        layout_exp = QVBoxLayout(self.tab_experimento)
        self.btn_paradigma = QPushButton("🎯 PASSO 1: Configurar Protocolo")
        self.btn_paradigma.setStyleSheet("background-color: #ff9800; color: black; font-weight: bold; padding: 10px;")
        self.btn_paradigma.clicked.connect(self.abrir_gravacao_paradigma)
        layout_exp.addWidget(self.btn_paradigma)

        self.salvar_dados_checkbox = QCheckBox("Permitir Guardar Dados (Épocas 1/3 Pré + Janelas + Relatório)")
        self.salvar_dados_checkbox.setChecked(True)
        self.salvar_dados_checkbox.stateChanged.connect(lambda state: setattr(self, 'salvar_dados', state == QtCore.Qt.Checked))
        layout_exp.addWidget(self.salvar_dados_checkbox)

        self.btn_iniciar_ia = QPushButton("▶ PASSO 2: INICIAR SESSÃO")
        self.btn_iniciar_ia.setStyleSheet("background-color: #2e7d32; font-weight: bold; padding: 15px; font-size: 14px;")
        self.btn_iniciar_ia.clicked.connect(self.iniciar_sessao_ml)
        layout_exp.addWidget(self.btn_iniciar_ia)

        group_mon = QGroupBox("Monitoramento BCI (Pesquisador)")
        layout_mon = QVBoxLayout()
        self.lbl_fase = QLabel("FASE: Parado")
        self.lbl_fase.setStyleSheet(estilo_status(Tema.REPOUSO))
        self.lbl_fase.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_predicao = QLabel("--")
        self.lbl_predicao.setFont(QtGui.QFont("Arial", 16, QtGui.QFont.Bold))
        self.lbl_predicao.setAlignment(QtCore.Qt.AlignCenter)

        self.gauge = GaugeWidget()
        self.telemetry = TelemetryWidget()

        layout_mon.addWidget(self.lbl_fase)
        layout_mon.addWidget(self.lbl_predicao)
        layout_mon.addWidget(self.gauge, alignment=QtCore.Qt.AlignHCenter)
        layout_mon.addWidget(self.telemetry)

        group_mon.setLayout(layout_mon)
        layout_exp.addWidget(group_mon)

        layout_exp.addStretch()
        self.tabs_controles.addTab(self.tab_experimento, "Sessão & IA")
        self.layout_left.addWidget(self.tabs_controles)

    def _sincronizar_checkbox_filtro_esquerda(self, state):
        ativo = (state == QtCore.Qt.Checked)
        if hasattr(self, 'combo_preset_filtro'):
            self.combo_preset_filtro.blockSignals(True)
            if not ativo:
                self.combo_preset_filtro.setCurrentIndex(7)
                self.spin_lowcut.setEnabled(False)
                self.spin_highcut.setEnabled(False)
            else:
                if self.combo_preset_filtro.currentIndex() == 7:
                    self.combo_preset_filtro.setCurrentIndex(0)
                    self.filtro_lowcut = 0.5
                    self.filtro_highcut = 30.0
                    self.spin_lowcut.setValue(0.5)
                    self.spin_highcut.setValue(30.0)
                self.spin_lowcut.setEnabled(True)
                self.spin_highcut.setEnabled(True)
            self.combo_preset_filtro.blockSignals(False)
        self._atualizar_texto_checkbox_filtro()
        self.atualizar_faixa_visual_fft()
        self.atualizar_graficos_ao_mudar_filtro()

    def _sincronizar_combo_ref_esquerda(self, idx):
        if hasattr(self, 'combo_ref_topo') and self.combo_ref_topo.currentIndex() != idx:
            self.combo_ref_topo.blockSignals(True)
            self.combo_ref_topo.setCurrentIndex(idx)
            self.combo_ref_topo.blockSignals(False)
        self.atualizar_graficos_ao_mudar_filtro()

    def _sincronizar_combo_ref_topo(self, idx):
        if self.combo_referencia.currentIndex() != idx:
            self.combo_referencia.setCurrentIndex(idx)

    def _ao_mudar_preset_filtro_topo(self, idx):
        presets = {
            0: (True, 0.5, 30.0),
            1: (True, 8.0, 30.0),
            2: (True, 0.5, 35.0),
            3: (True, 0.5, 5.0),
            4: (True, 8.0, 13.0),
            5: (True, 13.0, 30.0),
            6: (True, self.spin_lowcut.value(), self.spin_highcut.value()),
            7: (False, self.spin_lowcut.value(), self.spin_highcut.value()),
        }
        ativo, low_v, high_v = presets.get(idx, (True, 0.5, 30.0))

        self.spin_lowcut.blockSignals(True)
        self.spin_highcut.blockSignals(True)
        self.spin_lowcut.setValue(low_v)
        self.spin_highcut.setValue(high_v)
        self.spin_lowcut.setEnabled(ativo)
        self.spin_highcut.setEnabled(ativo)
        self.spin_lowcut.blockSignals(False)
        self.spin_highcut.blockSignals(False)

        self.filtro_lowcut = float(low_v)
        self.filtro_highcut = float(high_v)

        self.chk_filtro_bandpass.blockSignals(True)
        self.chk_filtro_bandpass.setChecked(ativo)
        self.chk_filtro_bandpass.blockSignals(False)

        self._atualizar_texto_checkbox_filtro()
        self.atualizar_faixa_visual_fft()
        self.atualizar_graficos_ao_mudar_filtro()

    def _ao_mudar_frequencias_manual_topo(self):
        low_v = float(self.spin_lowcut.value())
        high_v = float(self.spin_highcut.value())
        if low_v >= high_v:
            high_v = low_v + 1.0
            self.spin_highcut.blockSignals(True)
            self.spin_highcut.setValue(high_v)
            self.spin_highcut.blockSignals(False)

        self.filtro_lowcut = low_v
        self.filtro_highcut = high_v
        self.filtro_ordem = int(self.spin_ordem_filtro.value())

        presets_fixos = {(0.5, 30.0): 0, (8.0, 30.0): 1, (0.5, 35.0): 2, (0.5, 5.0): 3, (8.0, 13.0): 4, (13.0, 30.0): 5}
        chave = (round(low_v, 2), round(high_v, 2))
        self.combo_preset_filtro.blockSignals(True)
        if self.chk_filtro_bandpass.isChecked():
            self.combo_preset_filtro.setCurrentIndex(presets_fixos.get(chave, 6))
        else:
            self.combo_preset_filtro.setCurrentIndex(7)
        self.combo_preset_filtro.blockSignals(False)

        self._atualizar_texto_checkbox_filtro()
        self.atualizar_faixa_visual_fft()
        self.atualizar_graficos_ao_mudar_filtro()

    def _atualizar_texto_checkbox_filtro(self):
        if self.chk_filtro_bandpass.isChecked():
            self.chk_filtro_bandpass.setText(f"Ativar Filtro Passa-Banda ({self.filtro_lowcut:.1f}–{self.filtro_highcut:.1f} Hz)")
            self.chk_filtro_bandpass.setStyleSheet(f"color: {Tema.OK}; font-weight: bold;")
        else:
            self.chk_filtro_bandpass.setText("Filtro Passa-Banda Desativado (Banda Bruta)")
            self.chk_filtro_bandpass.setStyleSheet(f"color: {Tema.REPOUSO}; font-weight: bold;")

    def atualizar_faixa_visual_fft(self):
        if not hasattr(self, 'ax_fft'):
            return
        try:
            for patch in list(self.ax_fft.patches):
                patch.remove()
            for line in list(self.ax_fft.lines):
                if line not in getattr(self, 'lines_fft', []):
                    line.remove()

            if self.chk_filtro_bandpass.isChecked():
                self.ax_fft.axvspan(self.filtro_lowcut, self.filtro_highcut, color='#00e676', alpha=0.08)
                self.ax_fft.axvline(self.filtro_lowcut, color='#00e676', linestyle='--', lw=1.2, alpha=0.8)
                self.ax_fft.axvline(self.filtro_highcut, color='#00e676', linestyle='--', lw=1.2, alpha=0.8)
                self.ax_fft.set_xlabel(f'Frequência (Hz) — Faixa Verde = Banda Passante Ativa ({self.filtro_lowcut:.1f} a {self.filtro_highcut:.1f} Hz)', color='#aaaaaa')
            else:
                self.ax_fft.set_xlabel('Frequência (Hz) — Filtro Passa-Banda Desativado (Espectro Bruto)', color='#aaaaaa')
            self.can_fft.draw_idle()
        except Exception:
            pass

    def _atualizar_fs_aquisicao(self, val):
        self.fs = float(val)
        if hasattr(self, 'aquisicao') and self.aquisicao:
            self.aquisicao.fs = float(val)
        self.atualizar_graficos_ao_mudar_filtro()

    def _atualizar_barra_dsp(self):
        if not hasattr(self, 'lbl_status_dsp'):
            return
        if self.chk_filtro_bandpass.isChecked():
            f_str = f"ATIVO ({self.filtro_lowcut:.1f}–{self.filtro_highcut:.1f} Hz | Butterworth {self.filtro_ordem}ª Ordem)"
            cor = Tema.OK
        else:
            f_str = "DESATIVADO (Sinal Bruto Sem Filtro)"
            cor = Tema.REPOUSO
        self.lbl_status_dsp.setText(f"⚡ DSP AO VIVO (Gráfico, FFT e IA) ➔ Filtro: {f_str} | Re-Ref: {self.aviso_reref_atual}")
        self.lbl_status_dsp.setStyleSheet(
            f"color: {cor}; background-color: {Tema.PAINEL}; padding: 5px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;"
        )

    def _obter_canal_referencia(self, nome_alvo, matriz_local, canais_locais, matriz_completa=None):
        alvo_up = nome_alvo.strip().upper()
        alt_up = SINONIMOS_ELETRODOS.get(alvo_up, alvo_up)

        canais_loc_up = [str(c).strip().upper() for c in canais_locais]
        for cand in [alvo_up, alt_up]:
            if cand in canais_loc_up:
                idx = canais_loc_up.index(cand)
                if idx < matriz_local.shape[1]:
                    return matriz_local[:, idx]

        if matriz_completa is not None and matriz_completa.shape[0] >= matriz_local.shape[0]:
            fatia_placa = matriz_completa[-matriz_local.shape[0]:, :]
            if self.aquisicao and self.aquisicao.channels:
                mapa_placa = {str(k).strip().upper(): v for k, v in self.aquisicao.channels.items()}
                for cand in [alvo_up, alt_up]:
                    if cand in mapa_placa and 0 <= mapa_placa[cand] < fatia_placa.shape[1]:
                        return fatia_placa[:, mapa_placa[cand]]
            canais_tot_up = [str(c).strip().upper() for c in self.canais]
            for cand in [alvo_up, alt_up]:
                if cand in canais_tot_up:
                    idx = canais_tot_up.index(cand)
                    if idx < fatia_placa.shape[1]:
                        return fatia_placa[:, idx]
        return None

    def aplicar_rereferenciamento(self, matriz_dados, canais_selecionados, tipo_ref, matriz_completa=None):
        if tipo_ref == 0:
            self.aviso_reref_atual = "Original da Placa (Sem Re-ref)"
            return matriz_dados

        matriz_ref = matriz_dados.copy()
        fonte_completa = matriz_completa if matriz_completa is not None else getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)

        if tipo_ref in [1, 2]:
            sinal_c3 = self._obter_canal_referencia('C3', matriz_dados, canais_selecionados, fonte_completa)
            sinal_c4 = self._obter_canal_referencia('C4', matriz_dados, canais_selecionados, fonte_completa)
            fator = 0.55 if tipo_ref == 1 else 0.50
            nome_m = "Nihon Kohden 0.55*(C3+C4)" if tipo_ref == 1 else "Média Bipolar 0.50*(C3+C4)"
            if sinal_c3 is not None and sinal_c4 is not None:
                sinal_referencia = fator * (sinal_c3 + sinal_c4)
                matriz_ref = matriz_dados - sinal_referencia[:, np.newaxis]
                self.aviso_reref_atual = f"{nome_m} [ATIVO]"
            else:
                sinal_referencia = np.mean(matriz_dados, axis=1, keepdims=True)
                matriz_ref = matriz_dados - sinal_referencia
                self.aviso_reref_atual = f"⚠️ {nome_m} (C3/C4 ausentes -> Usando CAR)"

        elif tipo_ref == 3:
            sinal_referencia = np.mean(matriz_dados, axis=1, keepdims=True)
            matriz_ref = matriz_dados - sinal_referencia
            self.aviso_reref_atual = f"CAR (Média Comum de {matriz_dados.shape[1]} Canais) [ATIVO]"

        elif tipo_ref == 4:
            sinal_cz = self._obter_canal_referencia('CZ', matriz_dados, canais_selecionados, fonte_completa)
            if sinal_cz is not None:
                matriz_ref = matriz_dados - sinal_cz[:, np.newaxis]
                self.aviso_reref_atual = "Referência em Cz [ATIVO]"
            else:
                sinal_c3 = self._obter_canal_referencia('C3', matriz_dados, canais_selecionados, fonte_completa)
                sinal_c4 = self._obter_canal_referencia('C4', matriz_dados, canais_selecionados, fonte_completa)
                if sinal_c3 is not None and sinal_c4 is not None:
                    sinal_referencia = 0.50 * (sinal_c3 + sinal_c4)
                    matriz_ref = matriz_dados - sinal_referencia[:, np.newaxis]
                    self.aviso_reref_atual = "⚠️ Cz físico ausente -> Virtual Cz: 0.5*(C3+C4) [ATIVO]"
                else:
                    sinal_referencia = np.mean(matriz_dados, axis=1, keepdims=True)
                    matriz_ref = matriz_dados - sinal_referencia
                    self.aviso_reref_atual = "⚠️ Cz ausente -> Usando CAR [ATIVO]"

        elif tipo_ref == 5:
            sinal_m1 = self._obter_canal_referencia('M1', matriz_dados, canais_selecionados, fonte_completa)
            if sinal_m1 is None:
                sinal_m1 = self._obter_canal_referencia('A1', matriz_dados, canais_selecionados, fonte_completa)
            sinal_m2 = self._obter_canal_referencia('M2', matriz_dados, canais_selecionados, fonte_completa)
            if sinal_m2 is None:
                sinal_m2 = self._obter_canal_referencia('A2', matriz_dados, canais_selecionados, fonte_completa)

            if sinal_m1 is not None and sinal_m2 is not None:
                sinal_referencia = 0.50 * (sinal_m1 + sinal_m2)
                matriz_ref = matriz_dados - sinal_referencia[:, np.newaxis]
                self.aviso_reref_atual = "Mastoide/Auricular 0.5*(M1/A1 + M2/A2) [ATIVO]"
            else:
                sinal_referencia = np.mean(matriz_dados, axis=1, keepdims=True)
                matriz_ref = matriz_dados - sinal_referencia
                self.aviso_reref_atual = "⚠️ M1/M2/A1/A2 ausentes na placa -> Usando CAR [ATIVO]"

        return matriz_ref

    def _calcular_fft_sobre_janela(self, janela_processada, resetar_suavizacao=False):
        W = janela_processada.shape[0]
        if W < 8:
            return
        segmento = janela_processada - np.mean(janela_processada, axis=0, keepdims=True)
        hann = np.hanning(W)[:, np.newaxis]
        fft_vals = rfft(segmento * hann, n=self.x_size, axis=0)
        fft_mag = (4.0 / float(W)) * np.abs(fft_vals[:self.x_size // 2, :])

        f = 0.0 if resetar_suavizacao else float(self.aquisicao.fft_smooth_factor)
        mag_T = fft_mag.T
        n_ch = min(self.n_channels, mag_T.shape[0])
        self.aquisicao.fft_buffer_history[:n_ch, :] = (self.aquisicao.fft_buffer_history[:n_ch, :] * f) + (mag_T[:n_ch, :] * (1.0 - f))
        self.aquisicao.fft_data[:, :n_ch] = fft_mag[:, :n_ch]

    def processar_sinal_para_graficos(self, n_novos):
        if n_novos <= 0:
            return
        n_val = int(getattr(self.aquisicao, 'amostras_validas', 0))
        if n_val <= 0:
            return

        fs_val = float(self.spin_fs.value())
        W = min(n_val, max(n_novos + int(fs_val * 2.0), int(fs_val * 3.5)))

        janela_raw = np.nan_to_num(self.aquisicao.current_data[-W:, :self.n_channels].copy(), nan=0.0, posinf=0.0, neginf=0.0)
        fonte_raw = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
        fatia_completa = np.nan_to_num(fonte_raw[-W:, :].copy(), nan=0.0, posinf=0.0, neginf=0.0)

        janela_sem_dc = janela_raw - np.mean(janela_raw, axis=0, keepdims=True)
        tipo_ref = self.combo_referencia.currentIndex()
        janela_ref = self.aplicar_rereferenciamento(janela_sem_dc, self.canais, tipo_ref, matriz_completa=fatia_completa)

        if self.chk_filtro_bandpass.isChecked() and W >= 18:
            nyq = 0.5 * fs_val
            low_c = self.filtro_lowcut
            high_c = self.filtro_highcut
            ordem = self.filtro_ordem
            if 0 < low_c < high_c < nyq:
                sos = butter(ordem, [low_c / nyq, high_c / nyq], btype='band', output='sos')
                zi = sosfilt_zi(sos)[:, :, np.newaxis] * janela_ref[0:1, :]
                janela_proc, _ = sosfilt(sos, janela_ref, axis=0, zi=zi)
            else:
                janela_proc = janela_ref
        else:
            janela_proc = janela_ref

        chunk_proc = janela_proc[-n_novos:, :]
        self.aplicar_varredura_visual(chunk_proc)
        self._calcular_fft_sobre_janela(janela_proc, resetar_suavizacao=False)
        self._atualizar_barra_dsp()

    def atualizar_graficos_ao_mudar_filtro(self):
        if not hasattr(self, 'ax_time') or not hasattr(self, 'aquisicao'):
            return
        try:
            n_val = min(int(getattr(self.aquisicao, 'amostras_validas', 0)), self.x_size)
            if n_val < 4:
                self._atualizar_barra_dsp()
                return

            fs_val = float(self.spin_fs.value())
            dados_raw = np.nan_to_num(self.aquisicao.current_data[-n_val:, :self.n_channels].copy(), nan=0.0, posinf=0.0, neginf=0.0)
            fonte_raw = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
            fatia_completa = np.nan_to_num(fonte_raw[-n_val:, :].copy(), nan=0.0, posinf=0.0, neginf=0.0)

            dados_sem_dc = dados_raw - np.mean(dados_raw, axis=0, keepdims=True)
            tipo_ref = self.combo_referencia.currentIndex()
            dados_ref = self.aplicar_rereferenciamento(dados_sem_dc, self.canais, tipo_ref, matriz_completa=fatia_completa)

            if self.chk_filtro_bandpass.isChecked() and n_val >= 18:
                dados_proc = aplicar_filtro_bandpass_seguro(
                    dados_ref, fs_val,
                    lowcut=self.filtro_lowcut,
                    highcut=self.filtro_highcut,
                    order=self.filtro_ordem
                )
            else:
                dados_proc = dados_ref

            if n_val <= self.ptr_visual:
                self.current_data_visual[self.ptr_visual - n_val:self.ptr_visual, :] = dados_proc
            else:
                p_end = self.ptr_visual
                p_start = n_val - p_end
                self.current_data_visual[self.x_size - p_start:self.x_size, :] = dados_proc[:p_start, :]
                if p_end > 0:
                    self.current_data_visual[0:p_end, :] = dados_proc[p_start:, :]

            gap_size = int(fs_val * 0.02)
            if gap_size > 0:
                gap_end = self.ptr_visual + gap_size
                if gap_end <= self.x_size:
                    self.current_data_visual[self.ptr_visual:gap_end, :] = np.nan
                else:
                    p1 = self.x_size - self.ptr_visual
                    p2 = gap_size - p1
                    self.current_data_visual[self.ptr_visual:self.x_size, :] = np.nan
                    self.current_data_visual[0:p2, :] = np.nan

            w_fft = min(n_val, int(fs_val * 2.0))
            self._calcular_fft_sobre_janela(dados_proc[-w_fft:, :], resetar_suavizacao=True)
            self._atualizar_barra_dsp()
            self.atualizar_graficos_visuais(forcar=True)
        except Exception as e:
            print(f"[AVISO FILTRO VISUAL] {e}")

    def validar_canais_ia_na_placa(self):
        if not self.radio_placa.isChecked() or not self.aquisicao.channels:
            return True, []

        fonte = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
        mapa_limpo = {str(k).strip().upper(): v for k, v in self.aquisicao.channels.items()}
        faltantes = []
        for ch in self.canais_ia:
            ch_up = str(ch).strip().upper()
            alt_up = SINONIMOS_ELETRODOS.get(ch_up, ch_up)
            idx = mapa_limpo.get(ch_up, mapa_limpo.get(alt_up, None))
            if idx is None or idx >= fonte.shape[1]:
                faltantes.append(ch)
        return (len(faltantes) == 0), faltantes

    def abrir_selecao_canais_ia(self):
        canais_atuais = self.canais_base[:self.n_channels]
        dialogo = DialogoSelecaoCanaisIA(canais_atuais, self.canais_ia)
        if dialogo.exec_() == QDialog.Accepted:
            novos_canais = dialogo.obter_selecionados()
            if len(novos_canais) == 0:
                return QMessageBox.warning(self, "Aviso", "Selecione pelo menos 1 canal.")
            if self.model and hasattr(self.model, 'input_shape') and isinstance(self.model.input_shape, tuple) and len(self.model.input_shape) >= 3:
                ch_esperados = self.model.input_shape[-1]
                if len(novos_canais) != ch_esperados:
                    QMessageBox.warning(
                        self, "Erro de Dimensão",
                        f"O modelo carregado requer exatamente {ch_esperados} canais.\nVocê selecionou {len(novos_canais)}."
                    )
                    return self.abrir_selecao_canais_ia()
            self.canais_ia = novos_canais
            QMessageBox.information(self, "Canais IA", "Canais definidos para a IA:\n" + ", ".join(self.canais_ia))

    def mudar_numero_canais(self, num_ch):
        self.n_channels = num_ch
        if self.n_channels <= len(self.canais_base):
            self.canais = self.canais_base[:self.n_channels]
        else:
            self.canais = self.canais_base + [f"CH {i+1}" for i in range(len(self.canais_base), self.n_channels)]

        if hasattr(self, 'ch_texts'):
            for txt in self.ch_texts:
                try:
                    txt.remove()
                except Exception:
                    pass

        self.ax_time.clear()
        self.ax_time.set_xlim(0, self.x_size)
        self.ax_time.set_yticks([])
        for spine in self.ax_time.spines.values():
            spine.set_color('#555555')
        self.ax_time.spines['right'].set_visible(False)
        self.ax_time.spines['top'].set_visible(False)

        colors = ['#00bcd4', '#ff4081', '#71c671', '#e8c346', '#e68136', '#8959a8', '#d84e4e', '#8c564b']
        self.lines_time, self.ch_texts = [], []

        for i in range(self.n_channels):
            l, = self.ax_time.plot([], [], lw=1.2, color=colors[i % 8])
            self.lines_time.append(l)
            txt = self.ax_time.text(self.x_size + 10, 0, "", fontsize=9, fontweight='bold', color='#ffffff', verticalalignment='center')
            self.ch_texts.append(txt)

        self.atualizar_limites_temporal()
        self.can_time.draw_idle()

        self.ax_fft.clear()
        self.ax_fft.tick_params(colors='#ffffff', which='both')
        self.ax_fft.set_yscale('log')
        self.ax_fft.set_ylim(0.01, 100)
        self.ax_fft.set_xlim(0, 60)
        self.ax_fft.grid(True, which='both', color='#444444', alpha=0.8)
        self.ax_fft.set_ylabel('Magnitude (uV)', color='#aaaaaa')
        for spine in self.ax_fft.spines.values():
            spine.set_color('#555555')
        self.lines_fft = [self.ax_fft.plot([], [], lw=1.5, alpha=0.85, color=colors[i % 8])[0] for i in range(self.n_channels)]
        self.atualizar_faixa_visual_fft()
        self.can_fft.draw_idle()

        self.current_data_visual = np.zeros((self.x_size, self.n_channels))
        self.fft_buffer_history = np.zeros((self.n_channels, self.x_size // 2))
        self.ptr_visual = 0

        if hasattr(self, 'aquisicao') and self.aquisicao:
            self.aquisicao.num_canais = self.n_channels
            if hasattr(self.aquisicao, '_redimensionar_raw_data'):
                self.aquisicao._redimensionar_raw_data(max(self.aquisicao.raw_num_canais, self.n_channels))
            self.aquisicao.current_data = np.zeros((self.len_data, self.n_channels))
            self.aquisicao.amostras_validas = 0
            self.aquisicao.valid_samples = 0
            self.aquisicao.fft_buffer_history = np.zeros((self.n_channels, self.aquisicao.xlim_FFT))
            self.aquisicao.fft_data = np.zeros((self.aquisicao.xlim_FFT, self.n_channels))

    def add_class_ui(self, txt):
        idx = len(self.lista_lineedits)
        le = QLineEdit(txt)
        self.lista_lineedits.append(le)
        self.form_classes.addRow(f"{idx} ~ ", le)

    def clear_class_ui(self):
        while self.form_classes.rowCount() > 0:
            self.form_classes.removeRow(0)
        self.lista_lineedits.clear()

    def setup_tabs_graficos(self):
        self.lbl_status_dsp = QLabel("⚡ DSP AO VIVO: Inicializando...")
        self.layout_right.addWidget(self.lbl_status_dsp)

        self.tab_time = QWidget()
        l_time = QVBoxLayout(self.tab_time)

        self.group_filtro_topo = QGroupBox("🎛️ Controle de Filtragem e Re-Referência em Tempo Real (Gráficos & IA)")
        layout_filtro_topo = QHBoxLayout(self.group_filtro_topo)
        layout_filtro_topo.setContentsMargins(10, 8, 10, 8)
        layout_filtro_topo.setSpacing(8)

        lbl_banda = QLabel("Filtro:")
        lbl_banda.setStyleSheet(f"color: {Tema.DIREITA}; font-weight: bold;")
        layout_filtro_topo.addWidget(lbl_banda)

        self.combo_preset_filtro = QComboBox()
        self.combo_preset_filtro.addItems([
            "0.5 – 30.0 Hz (SCP + Mu + Beta - Recomendado IA)",
            "8.0 – 30.0 Hz (Mu + Beta Clássico)",
            "0.5 – 35.0 Hz (SCP + Mu + Beta + Gama Baixo)",
            "0.5 – 5.0 Hz (Apenas Potenciais Corticais Lentos - SCP)",
            "8.0 – 13.0 Hz (Apenas Ritmo Mu / Alfa)",
            "13.0 – 30.0 Hz (Apenas Ritmo Beta)",
            "Personalizado (Ajuste Manual)",
            "Desativado (Sinal Bruto Sem Filtro)"
        ])
        self.combo_preset_filtro.setCurrentIndex(0)
        self.combo_preset_filtro.setStyleSheet("font-weight: bold; color: #00e676; min-width: 240px;")
        self.combo_preset_filtro.currentIndexChanged.connect(self._ao_mudar_preset_filtro_topo)
        layout_filtro_topo.addWidget(self.combo_preset_filtro)

        layout_filtro_topo.addWidget(QLabel("Low:"))
        self.spin_lowcut = QDoubleSpinBox()
        self.spin_lowcut.setRange(0.1, 99.0)
        self.spin_lowcut.setSingleStep(0.5)
        self.spin_lowcut.setDecimals(1)
        self.spin_lowcut.setValue(self.filtro_lowcut)
        self.spin_lowcut.setSuffix(" Hz")
        self.spin_lowcut.valueChanged.connect(self._ao_mudar_frequencias_manual_topo)
        layout_filtro_topo.addWidget(self.spin_lowcut)

        layout_filtro_topo.addWidget(QLabel("High:"))
        self.spin_highcut = QDoubleSpinBox()
        self.spin_highcut.setRange(1.0, 200.0)
        self.spin_highcut.setSingleStep(1.0)
        self.spin_highcut.setDecimals(1)
        self.spin_highcut.setValue(self.filtro_highcut)
        self.spin_highcut.setSuffix(" Hz")
        self.spin_highcut.valueChanged.connect(self._ao_mudar_frequencias_manual_topo)
        layout_filtro_topo.addWidget(self.spin_highcut)

        layout_filtro_topo.addWidget(QLabel("Ordem:"))
        self.spin_ordem_filtro = QSpinBox()
        self.spin_ordem_filtro.setRange(1, 8)
        self.spin_ordem_filtro.setValue(self.filtro_ordem)
        self.spin_ordem_filtro.valueChanged.connect(self._ao_mudar_frequencias_manual_topo)
        layout_filtro_topo.addWidget(self.spin_ordem_filtro)

        lbl_ref_topo = QLabel("| Re-Ref:")
        lbl_ref_topo.setStyleSheet(f"color: {Tema.REPOUSO}; font-weight: bold;")
        layout_filtro_topo.addWidget(lbl_ref_topo)

        self.combo_ref_topo = QComboBox()
        self.combo_ref_topo.addItems([
            "Sem Re-ref (Placa)",
            "Nihon 0.55*(C3+C4)",
            "Bipolar 0.50*(C3+C4)",
            "CAR (Média Comum)",
            "Referência Cz",
            "Mastoide (M1/M2)"
        ])
        self.combo_ref_topo.setCurrentIndex(3)
        self.combo_ref_topo.setStyleSheet("font-weight: bold; color: #ffc93c;")
        self.combo_ref_topo.currentIndexChanged.connect(self._sincronizar_combo_ref_topo)
        layout_filtro_topo.addWidget(self.combo_ref_topo)

        layout_filtro_topo.addWidget(QLabel("| Escala:"))
        self.spin_escala_visual = QSpinBox()
        self.spin_escala_visual.setRange(10, 10000)
        self.spin_escala_visual.setValue(self.escala_visual)
        self.spin_escala_visual.setSuffix(" uV")
        self.spin_escala_visual.valueChanged.connect(self.mudar_escala_manual)
        layout_filtro_topo.addWidget(self.spin_escala_visual)

        self.chk_escala_auto = QCheckBox("Auto")
        self.chk_escala_auto.stateChanged.connect(lambda state: setattr(self, 'escala_auto', state == QtCore.Qt.Checked))
        layout_filtro_topo.addWidget(self.chk_escala_auto)

        layout_filtro_topo.addStretch()
        l_time.addWidget(self.group_filtro_topo)

        self.fig_time = Figure(figsize=(5, 3), dpi=100)
        self.can_time = FigureCanvas(self.fig_time)
        self.fig_time.subplots_adjust(left=0.02, right=0.92, top=0.98, bottom=0.08)
        self.ax_time = self.fig_time.add_subplot(111)
        self.fig_time.patch.set_facecolor('#2b2b2b')
        self.ax_time.set_facecolor('#2b2b2b')
        self.ax_time.tick_params(colors='#ffffff')
        l_time.addWidget(self.can_time, 1)
        self.tabs_graficos.addTab(self.tab_time, "Série Temporal (Pós-DSP)")

        self.tab_fft = QWidget()
        l_fft = QVBoxLayout(self.tab_fft)
        tb_fft = QHBoxLayout()
        self.spin_smooth = QDoubleSpinBox()
        self.spin_smooth.setRange(0, 0.99)
        self.spin_smooth.setSingleStep(0.1)
        self.spin_smooth.valueChanged.connect(self.mudar_smoothfactor)
        tb_fft.addWidget(QLabel("Smooth:"))
        tb_fft.addWidget(self.spin_smooth)
        tb_fft.addStretch()
        l_fft.addLayout(tb_fft)

        self.fig_fft = Figure(figsize=(5, 3), dpi=100)
        self.can_fft = FigureCanvas(self.fig_fft)
        self.fig_fft.subplots_adjust(left=0.06, right=0.96, top=0.95, bottom=0.15)
        self.ax_fft = self.fig_fft.add_subplot(111)
        self.fig_fft.patch.set_facecolor('#2b2b2b')
        self.ax_fft.set_facecolor('#2b2b2b')
        l_fft.addWidget(self.can_fft, 1)
        self.tabs_graficos.addTab(self.tab_fft, "FFT (Espectro Pós-DSP)")

        self.tabs_graficos.currentChanged.connect(lambda _: self.atualizar_graficos_visuais(forcar=True))

    def mudar_escala_manual(self, valor):
        self.escala_visual = valor
        self.atualizar_limites_temporal()
        self.can_time.draw_idle()

    def atualizar_limites_temporal(self):
        fator_espacamento = 1.4
        top = self.n_channels * self.escala_visual * fator_espacamento
        self.ax_time.set_ylim(-self.escala_visual, top + self.escala_visual)

    def mudar_smoothfactor(self):
        self.aquisicao.fft_smooth_factor = self.spin_smooth.value()

    def aplicar_varredura_visual(self, chunk):
        if chunk is None or len(chunk) == 0:
            return
        n_samples = len(chunk)
        if n_samples > self.x_size:
            chunk = chunk[-self.x_size:]
            n_samples = self.x_size

        end_ptr = self.ptr_visual + n_samples
        if end_ptr <= self.x_size:
            self.current_data_visual[self.ptr_visual:end_ptr, :] = chunk
        else:
            part1 = self.x_size - self.ptr_visual
            part2 = n_samples - part1
            self.current_data_visual[self.ptr_visual:self.x_size, :] = chunk[:part1, :]
            self.current_data_visual[0:part2, :] = chunk[part1:, :]

        self.ptr_visual = (self.ptr_visual + n_samples) % self.x_size
        gap_size = int(self.spin_fs.value() * 0.02)
        if gap_size > 0:
            gap_end = self.ptr_visual + gap_size
            if gap_end <= self.x_size:
                self.current_data_visual[self.ptr_visual:gap_end, :] = np.nan
            else:
                p1 = self.x_size - self.ptr_visual
                p2 = gap_size - p1
                self.current_data_visual[self.ptr_visual:self.x_size, :] = np.nan
                self.current_data_visual[0:p2, :] = np.nan

    def _registrar_bloco_bruto(self, chunk_np):
        n_amostras, ch_chegados = chunk_np.shape
        if hasattr(self.aquisicao, '_redimensionar_raw_data') and ch_chegados > self.aquisicao.raw_num_canais:
            self.aquisicao._redimensionar_raw_data(ch_chegados)

        if hasattr(self.aquisicao, 'raw_data'):
            self.aquisicao.raw_data = np.roll(self.aquisicao.raw_data, -n_amostras, axis=0)
            self.aquisicao.raw_data[-n_amostras:, :ch_chegados] = chunk_np

        if ch_chegados < self.n_channels:
            pad = np.zeros((n_amostras, self.n_channels - ch_chegados))
            chunk_vis = np.hstack((chunk_np, pad))
        else:
            chunk_vis = chunk_np[:, :self.n_channels]

        self.aquisicao.current_data = np.roll(self.aquisicao.current_data, -n_amostras, axis=0)
        self.aquisicao.current_data[-n_amostras:, :] = chunk_vis
        self.aquisicao.amostras_validas = min(self.len_data, getattr(self.aquisicao, 'amostras_validas', 0) + n_amostras)
        self.aquisicao.valid_samples = self.aquisicao.amostras_validas
        self.aquisicao.amostras_totais = getattr(self.aquisicao, 'amostras_totais', 0) + n_amostras

    def _gerar_bloco_sintetico(self, n_sim):
        fs_val = float(self.spin_fs.value())
        t = (np.arange(self._sim_sample_idx, self._sim_sample_idx + n_sim) / fs_val)[:, np.newaxis]
        self._sim_sample_idx += n_sim
        modo_comum = 45.0 * np.sin(2.0 * np.pi * 3.0 * t) + 30.0 * np.sin(2.0 * np.pi * 55.0 * t)
        fases = np.linspace(0, np.pi, self.n_channels)[np.newaxis, :]
        ondas_scp_mu_beta = (
            22.0 * np.sin(2.0 * np.pi * 2.0 * t + fases)
            + 30.0 * np.sin(2.0 * np.pi * 10.0 * t + fases)
            + 18.0 * np.sin(2.0 * np.pi * 20.0 * t - fases)
        )
        ruido = np.random.randn(n_sim, self.n_channels) * 4.0
        return modo_comum + ondas_scp_mu_beta + ruido

    def update_loop_continuo(self):
        if self.radio_sim.isChecked():
            n_sim = max(1, int(self.spin_fs.value() * 0.04))
            chunk = self._gerar_bloco_sintetico(n_sim)
            self._registrar_bloco_bruto(chunk)
            if self.salvar_dados and self.paradigma_win and self.paradigma_win.isVisible() and self.paradigma_win.estado_atual not in ["STANDBY", "CONCLUIDO"]:
                self.dados_guardados.extend(chunk.tolist())
            self.processar_sinal_para_graficos(n_sim)
            self.atualizar_graficos_visuais()

        elif self.radio_csv.isChecked():
            self.atualizar_dados_offline()

        elif self.radio_placa.isChecked():
            if not getattr(self.aquisicao, 'conectado', False):
                return
            try:
                chunk = self.aquisicao.adquirir()
                if chunk is not None and len(chunk) > 0:
                    chunk_np = np.array(chunk)[:, :self.n_channels]
                    if self.salvar_dados and self.paradigma_win and self.paradigma_win.isVisible() and self.paradigma_win.estado_atual not in ["STANDBY", "CONCLUIDO"]:
                        n_novo = len(chunk_np)
                        n_tot = int(getattr(self.aquisicao, 'ultimo_ch_chegados', 0) or 0)
                        raw = getattr(self.aquisicao, 'raw_data', None)
                        if raw is not None and n_tot > 0 and 0 < n_novo <= raw.shape[0] and n_tot <= raw.shape[1]:
                            self.dados_guardados.extend(raw[-n_novo:, :n_tot].tolist())
                        else:
                            self.dados_guardados.extend(chunk_np.tolist())
                    self.processar_sinal_para_graficos(len(chunk_np))
                    self.atualizar_graficos_visuais()
            except Exception as e:
                print(f"[AVISO LOOP PLACA] {e}")

    def atualizar_dados_offline(self):
        if self.dados_arquivo is None or len(self.dados_arquivo) == 0:
            return

        fs_atual = self.spin_fs.value()
        chunk_size = max(1, int(fs_atual * 0.04))

        if self.ponteiro_arquivo >= len(self.dados_arquivo):
            if self.paradigma_win is None or not self.paradigma_win.isVisible() or self.paradigma_win.estado_atual in ["STANDBY", "CONCLUIDO"]:
                self.ponteiro_arquivo = 0
            else:
                return

        fim_fatia = min(self.ponteiro_arquivo + chunk_size, len(self.dados_arquivo))
        novos_dados = self.dados_arquivo[self.ponteiro_arquivo:fim_fatia]
        self.ponteiro_arquivo = fim_fatia
        n_novos = len(novos_dados)

        self._registrar_bloco_bruto(novos_dados)
        if self.salvar_dados and self.paradigma_win and self.paradigma_win.isVisible() and self.paradigma_win.estado_atual not in ["STANDBY", "CONCLUIDO"]:
            self.dados_guardados.extend(np.asarray(novos_dados).tolist())

        self.processar_sinal_para_graficos(n_novos)
        self.atualizar_graficos_visuais()

    def atualizar_graficos_visuais(self, forcar=False):
        self._frame_counter += 1
        if not forcar and self.paradigma_win and self.paradigma_win.isVisible() and (self._frame_counter % 2 != 0):
            return

        try:
            if len(self.current_data_visual.shape) < 2 or self.current_data_visual.shape[0] < self.x_size or self.current_data_visual.shape[1] < self.n_channels:
                return

            if self.tabs_graficos.currentIndex() == 0:
                if self.escala_auto:
                    mins = np.nanmin(self.current_data_visual, axis=0)
                    maxs = np.nanmax(self.current_data_visual, axis=0)
                    amp = np.nanmax(maxs - mins)
                    if np.isfinite(amp) and amp > 1:
                        self.spin_escala_visual.blockSignals(True)
                        self.spin_escala_visual.setValue(int(amp * 0.8))
                        self.spin_escala_visual.blockSignals(False)
                        self.escala_visual = int(amp * 0.8)
                        self.atualizar_limites_temporal()

                x = np.arange(self.x_size)
                for i, l in enumerate(self.lines_time):
                    if i >= self.n_channels:
                        break
                    off = (self.n_channels - 1 - i) * self.escala_visual * 1.4
                    recorte_y = self.current_data_visual[:, i]
                    media = np.nanmean(recorte_y) if not np.all(np.isnan(recorte_y)) else 0.0
                    y = recorte_y - media
                    l.set_data(x, y + off)
                    self.ch_texts[i].set_text(self.canais[i])
                    self.ch_texts[i].set_color(l.get_color())
                    self.ch_texts[i].set_position((self.x_size + 10, off))
                self.can_time.draw_idle()

            elif self.tabs_graficos.currentIndex() == 1:
                fs_atual = self.spin_fs.value()
                xf = np.linspace(0, fs_atual / 2.0, self.x_size // 2)
                if self.aquisicao.fft_buffer_history.shape[1] == self.x_size // 2:
                    for i, l in enumerate(self.lines_fft):
                        if i >= self.n_channels:
                            break
                        l.set_data(xf, np.maximum(self.aquisicao.fft_buffer_history[i], 1e-4))
                    self.can_fft.draw_idle()
        except Exception:
            pass
    def obter_nomes_classes(self):
        return [le.text().strip() if le.text().strip() else f"Classe {i}" for i, le in enumerate(self.lista_lineedits)]

    def limpar_historico_trial(self):
        self.historico_probs.clear()
        self.trial_predicts_log = []
        self.gravador_trial_preds = []
        self.gravador_trial_probs = []
        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        self._vencedor_aguardando_100 = None
        self.feedback_congelado = False
        self.feedback_repouso = False
        self._relogio_estado_acao.restart()
        self.cue_amostra_ref = int(getattr(self.aquisicao, 'amostras_totais', 0))
        self.decisao_cue = None
        self.telemetry.update_telemetry([], [], [], self.worker_ia.epocas_puladas if self.worker_ia else 0)

    def resetar_interface_pos_sessao(self):
        """
        Reseta completamente todos os buffers, variáveis de sessão, pesos temporários do modelo,
        telemetria e janelas para permitir configurar e rodar uma nova sessão imediatamente.
        """
        if self.timer_largada is not None and self.timer_largada.isActive():
            self.timer_largada.stop()

        # 1. Fecha e limpa a janela de execução do paradigma anterior
        if self.paradigma_win is not None:
            try:
                self.paradigma_win.parar_todos_timers()
                self.paradigma_win.close()
                self.paradigma_win.deleteLater()
            except Exception:
                pass
            self.paradigma_win = None

        # 2. Limpa todos os buffers de gravação, treino, teste e cofres
        nomes = self.obter_nomes_classes()
        self.dados_guardados.clear()
        self.marcacoes.clear()
        self.historico_trials_real.clear()
        self.buffer_dados_treino.clear()
        self.buffer_labels_treino.clear()
        self.buffer_grupos_treino.clear()
        self.buffer_dados_teste.clear()
        self.buffer_labels_teste.clear()
        self.preds_online_teste.clear()

        self.cofre_janelas_ia = {i: [] for i in range(len(nomes))}
        self.preds_janelas_cofre.clear()
        self.cofre_epocas_estendidas_1_3 = {i: [] for i in range(len(nomes))}
        self.cofre_baseline_repouso.clear()

        self.ocorreu_transfer_learning = False
        self.decisao_cue = None
        self.feedback_congelado = False
        self.feedback_repouso = False
        self.cue_amostra_ref = 0

        self.historico_probs.clear()
        self.trial_predicts_log.clear()
        self.gravador_trial_preds.clear()
        self.gravador_trial_probs.clear()

        self.fechamento_atual_esq = 0.0
        self.fechamento_atual_dir = 0.0
        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        self._vencedor_aguardando_100 = None

        # 3. Limpa filas do WorkerIA e restaura os pesos originais do modelo base carregado (.h5)
        if self.worker_ia is not None:
            self.worker_ia.limpar_filas()
            if self.pesos_iniciais_modelo is not None:
                self.worker_ia.restaurar_pesos_base(self.pesos_iniciais_modelo)

        # 4. Reinicia ponteiros de Playback CSV / Sintético e contadores de aquisição
        self.ponteiro_arquivo = 0
        self._sim_sample_idx = 0
        if hasattr(self, 'aquisicao') and self.aquisicao is not None:
            self.aquisicao.amostras_totais = 0
            if self.radio_csv.isChecked() or self.radio_sim.isChecked():
                self.aquisicao.amostras_validas = 0
                self.aquisicao.valid_samples = 0
                self.aquisicao.current_data.fill(0.0)
                if hasattr(self.aquisicao, 'raw_data'):
                    self.aquisicao.raw_data.fill(0.0)

        # 5. Reseta os widgets visuais do painel do pesquisador (Velocímetro, Telemetria, Labels e Botões)
        self.gauge.reset_position()
        self.telemetry.lista_trials.clear()
        self.telemetry.update_telemetry([], [], [], 0)

        self.lbl_predicao.setText("--")
        self.lbl_predicao.setStyleSheet(estilo_status(Tema.TEXTO))
        self.lbl_fase.setText("FASE: Parado (Pronto para Nova Sessão)")
        self.lbl_fase.setStyleSheet(estilo_status(Tema.REPOUSO))

        self.btn_iniciar_ia.setEnabled(True)
        self.btn_iniciar_ia.setText("▶ PASSO 2: INICIAR SESSÃO")

        # 6. Garante estado neutro (mãos abertas) no Unity VR
        if self.unity is not None:
            self._enviar_pesos_unity(forcar=True)
            self.unity.send("CUE_REST")

        print("🔄 [RESET COMPLETO] Todos os buffers e variáveis foram zerados. Pronto para nova configuração e sessão!")

    def abrir_gravacao_paradigma(self):
        nomes = self.obter_nomes_classes()
        if not nomes:
            return QMessageBox.warning(self, "Aviso", "Adicione pelo menos 1 classe no Gabarito!")

        win_config = JanelaConfiguracaoParadigma(self.unity is not None, nomes, playback_mode=self.radio_csv.isChecked())
        if win_config.exec_() == QDialog.Accepted:
            if self.paradigma_win is not None:
                try:
                    self.paradigma_win.parar_todos_timers()
                    self.paradigma_win.close()
                    self.paradigma_win.deleteLater()
                except Exception:
                    pass

            janela_ms_modelo = int((self.spin_shape_time.value() / float(max(1, self.spin_fs_modelo.value()))) * 1000.0)
            self.paradigma_win = JanelaExecucaoParadigma(
                win_config.configs,
                unity_sender=self.unity,
                janela_ms_modelo=janela_ms_modelo
            )
            self.paradigma_win.sinal_extrair_dado.connect(self.processar_epoca_ia)
            self.paradigma_win.sinal_iniciar_pausa.connect(self.iniciar_pausa_tecnica)
            self.paradigma_win.sessao_concluida.connect(self.finalizar_sessao)
            self.paradigma_win.sinal_inicio_acao.connect(self.limpar_historico_trial)
            self.paradigma_win.sinal_janelas_decisao.connect(self.processar_janelas_decisao)
            self.paradigma_win.sinal_estado_mudou.connect(self._ao_mudar_estado_paradigma)
            self.paradigma_win.show()

    def iniciar_sessao_ml(self):
        if self.paradigma_win is None or not self.paradigma_win.isVisible():
            return QMessageBox.warning(self, "Aviso", "Configure o Protocolo primeiro (Passo 1)!")

        if self.radio_csv.isChecked() and (self.dados_arquivo is None or len(self.dados_arquivo) == 0):
            return QMessageBox.warning(self, "Erro de Playback", "Nenhum arquivo CSV foi carregado para o modo Playback Offline!")

        if self.radio_placa.isChecked() and not getattr(self.aquisicao, 'conectado', False):
            return QMessageBox.warning(self, "Aviso", "A placa não está conectada!")

        canais_ok, faltantes = self.validar_canais_ia_na_placa()
        if not canais_ok:
            resp = QMessageBox.warning(
                self, "Canais Ausentes na Placa",
                f"Os seguintes canais da IA não foram encontrados no mapeamento da placa:\n{', '.join(faltantes)}\n\n"
                "Deseja continuar mesmo assim?",
                QMessageBox.Yes | QMessageBox.No
            )
            if resp == QMessageBox.No:
                return

        modo_sessao = self.paradigma_win.configs.get('modo_sessao', 0)

        if not self.unity and not self.radio_sim.isChecked():
            if QMessageBox.question(self, "Aviso", "Unity VR desligado. Continuar apenas no visor 2D?", QMessageBox.Yes | QMessageBox.No) == QMessageBox.No:
                return
        if modo_sessao != 2 and (not self.model or not self.worker_ia):
            if QMessageBox.question(self, "Aviso", "Nenhum modelo IA carregado. Simular predições aleatórias?", QMessageBox.Yes | QMessageBox.No) == QMessageBox.No:
                return

        nomes = self.obter_nomes_classes()
        self.dados_guardados = []
        self.marcacoes = []
        self.historico_trials_real = []
        self.buffer_dados_treino = []
        self.buffer_labels_treino = []
        self.buffer_grupos_treino = []
        self.buffer_dados_teste = []
        self.buffer_labels_teste = []
        self.preds_online_teste = []

        if self.worker_ia:
            self.worker_ia.limpar_filas()
            self.worker_ia.configurar_tl(self.paradigma_win.configs)
        self.cofre_janelas_ia = {i: [] for i in range(len(nomes))}
        self.preds_janelas_cofre = {}
        self.cofre_epocas_estendidas_1_3 = {i: [] for i in range(len(nomes))}
        self.cofre_baseline_repouso = []

        self.ocorreu_transfer_learning = False
        self.historico_probs = []
        self.trial_predicts_log = []
        self.fechamento_atual_esq = 0.0
        self.fechamento_atual_dir = 0.0
        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        self._vencedor_aguardando_100 = None
        self.feedback_congelado = False
        self.feedback_repouso = False
        self._enviar_pesos_unity(forcar=True)

        self.telemetry.lista_trials.clear()
        self.telemetry.update_telemetry([], [], [], 0)
        self.gauge.reset_position()

        if self.radio_csv.isChecked():
            self.ponteiro_arquivo = 0

        self.btn_iniciar_ia.setEnabled(False)
        self.btn_iniciar_ia.setText("A preencher buffer inicial...")

        self.timer_largada = QTimer(self)
        self.timer_largada.timeout.connect(self.checar_largada)
        self.timer_largada.start(100)

    def checar_largada(self):
        fs_eq = self.spin_fs.value()
        fs_ia = self.spin_fs_modelo.value()
        pts_ia = self.spin_shape_time.value()
        pts_reais = int(pts_ia * (fs_eq / float(fs_ia))) if fs_eq != fs_ia else pts_ia
        pts_necessarios = int(pts_reais * (4.0 / 3.0))

        amostras_reais = getattr(self.aquisicao, 'amostras_validas', 0)
        if amostras_reais >= pts_necessarios:
            self.timer_largada.stop()
            self.lbl_fase.setText("SESSÃO EM ANDAMENTO")
            self.lbl_fase.setStyleSheet(estilo_status(Tema.OK))
            self.btn_iniciar_ia.setText("Sessão Ativa")
            self.paradigma_win.iniciar_paradigma()

    def _preprocessar_recorte(self, dados_brutos, pts_alvo):
        fs_equip = self.spin_fs.value()
        fs_ia = self.spin_fs_modelo.value()
        tipo_ref = self.combo_referencia.currentIndex()
        fonte_completa = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)

        dados_sem_dc = dados_brutos - np.mean(dados_brutos, axis=0, keepdims=True)
        dados_ref = self.aplicar_rereferenciamento(dados_sem_dc, self.canais_ia, tipo_ref, matriz_completa=fonte_completa)

        if self.chk_filtro_bandpass.isChecked():
            dados_filtrados = aplicar_filtro_bandpass_seguro(
                dados_ref, fs_equip,
                lowcut=self.filtro_lowcut,
                highcut=self.filtro_highcut,
                order=self.filtro_ordem
            )
        else:
            dados_filtrados = dados_ref

        if fs_equip != fs_ia or dados_filtrados.shape[0] != pts_alvo:
            dados_res = resample(dados_filtrados, pts_alvo, axis=0)
        else:
            dados_res = dados_filtrados

        dados_norm = normalizar_zscore_2d(dados_res)
        return dados_res, dados_norm

    def _filtrar_segmento(self, seg):
        fs_equip = self.spin_fs.value()
        tipo_ref = self.combo_referencia.currentIndex()
        fonte_completa = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
        ref = self.aplicar_rereferenciamento(seg - np.mean(seg, axis=0, keepdims=True),
                                             self.canais_ia, tipo_ref, matriz_completa=fonte_completa)
        if self.chk_filtro_bandpass.isChecked():
            return aplicar_filtro_bandpass_seguro(ref, fs_equip, lowcut=self.filtro_lowcut,
                                                  highcut=self.filtro_highcut, order=self.filtro_ordem)
        return ref

    def _mapear_probs_feedback(self, probs):
        nomes = self.obter_nomes_classes()
        p_left, p_right, p_rest = 0.0, 0.0, 0.0
        for idx_c, p_val in enumerate(probs):
            n_c = nomes[idx_c].lower() if idx_c < len(nomes) else ""
            if "esquerda" in n_c or "left" in n_c:
                p_left = p_val
            elif "direita" in n_c or "right" in n_c:
                p_right = p_val
            else:
                p_rest = p_val
        return p_left, p_right, p_rest

    def _congelar_feedback_na_decisao(self, prob_media):
        """Quando o TTA cue-locked decide o trial (~1,6s), trava o alvo na mão vencedora sem pulo."""
        if not prob_media:
            return
        nomes = self.obter_nomes_classes()
        idx = int(np.argmax(prob_media))
        conf = float(prob_media[idx])
        nome = nomes[idx].lower() if idx < len(nomes) else ""

        self.feedback_congelado = True
        self._confianca_acao_atual = conf

        if "esquerda" in nome or "left" in nome:
            comando = "ESQUERDA"
            self.fechamento_alvo_esq = 1.0
            self.fechamento_alvo_dir = 0.0
        elif "direita" in nome or "right" in nome:
            comando = "DIREITA"
            self.fechamento_alvo_esq = 0.0
            self.fechamento_alvo_dir = 1.0
        else:
            comando = "CENTRO"
            self.fechamento_alvo_esq = 0.0
            self.fechamento_alvo_dir = 0.0

        p_left, p_right, p_rest = self._mapear_probs_feedback(prob_media)

        pw = self.paradigma_win
        if pw and pw.isVisible() and pw.widget_feedback:
            wf = pw.widget_feedback
            if isinstance(wf, CubeFeedbackWidget):
                wf.forcar_decisao(comando, conf)
            elif isinstance(wf, GaugeWidget):
                wf.set_probabilities(p_left, p_right, p_rest)
        self.gauge.set_probabilities(p_left, p_right, p_rest)

        self.lbl_predicao.setText(nomes[idx].upper() if idx < len(nomes) else f"CLASSE {idx}")
        if comando == "ESQUERDA":
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.ESQUERDA))
        elif comando == "DIREITA":
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.DIREITA))
        else:
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.REPOUSO))

    def processar_janelas_decisao(self, label_real):
        pw = self.paradigma_win
        if pw is None or not getattr(pw, 'cue_locked_ativo', False):
            return
        cfg = pw.configs
        fs_equip = float(self.spin_fs.value())
        fs_ia = float(max(1, self.spin_fs_modelo.value()))
        pts_ia = int(self.spin_shape_time.value())
        pts_reais = int(pts_ia * (fs_equip / fs_ia)) if fs_equip != fs_ia else pts_ia
        passo = max(10, int(cfg.get('cue_passo_ms', 50)))
        lat_ms = int(cfg.get('cue_lat_ms', 0))
        fins_ms = list(range(int(cfg.get('cue_ini_ms', 900)), int(cfg.get('cue_fim_ms', 1100)) + 1, passo))
        agora = int(getattr(self.aquisicao, 'amostras_totais', 0))
        offs = [agora - (self.cue_amostra_ref + int(round((m + lat_ms) * fs_equip / 1000.0))) for m in fins_ms]

        buf = self.aquisicao.pegar_canais_especificos(self.canais_ia)
        disp = int(getattr(self.aquisicao, 'amostras_validas', 0))
        X = extrair_janelas_cue_locked(buf, offs, pts_reais, pts_ia, int(fs_equip * 2.0), disp, self._filtrar_segmento)
        if X is None:
            print("[CUE-LOCKED] Janelas indisponíveis neste trial; usando a decisão WMA tradicional.")
            return

        nomes = self.obter_nomes_classes()
        n_cls = max(2, len(nomes))
        modo_sessao = cfg.get('modo_sessao', 0)
        if modo_sessao == 2:
            p = [0.05] * n_cls
            p[label_real if label_real < n_cls else 0] = 0.90
            probs = np.tile(np.array(p, dtype=float), (len(X), 1))
        elif self.worker_ia and self.worker_ia.rodando:
            try:
                raw = np.asarray(self.worker_ia.predict_seguro(X), dtype=float)
            except Exception as e:
                print(f"[CUE-LOCKED] Erro na predição: {e}")
                return
            if raw.ndim == 1 or raw.shape[1] == 1:
                p1 = raw.reshape(-1)
                probs = np.stack([1.0 - p1, p1], axis=1)
            else:
                probs = raw
        else:
            probs = np.random.dirichlet(np.ones(n_cls), size=len(X))

        preds_win = [int(np.argmax(p)) for p in probs]
        self.decisao_cue = {'prob_media': probs.mean(axis=0).tolist(), 'preds': preds_win}
        self._congelar_feedback_na_decisao(self.decisao_cue['prob_media'])

        usar_tl = (getattr(pw, 'fase_atual', 'TESTE') == "CALIBRACAO" and modo_sessao == 0)
        for w, pr in zip(X, preds_win):
            if usar_tl:
                self.buffer_dados_treino.append(w)
                self.buffer_labels_treino.append(int(label_real))
                self.buffer_grupos_treino.append(len(self.historico_trials_real))
            else:
                self.buffer_dados_teste.append(w)
                self.buffer_labels_teste.append(int(label_real))
                self.preds_online_teste.append(pr)

    def _epoca_duracao_real(self, pts_equip, pts_saida):
        fs_equip = self.spin_fs.value()
        buf = self.aquisicao.pegar_canais_especificos(self.canais_ia)
        if buf.shape[0] < pts_equip:
            return None
        disp = int(getattr(self.aquisicao, 'amostras_validas', 0))
        margem = min(int(fs_equip * 2.0), max(0, disp - pts_equip), buf.shape[0] - pts_equip)
        bruto = buf[-(pts_equip + margem):, :].copy()
        tipo_ref = self.combo_referencia.currentIndex()
        fonte_completa = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
        ref = self.aplicar_rereferenciamento(bruto - np.mean(bruto, axis=0, keepdims=True),
                                             self.canais_ia, tipo_ref, matriz_completa=fonte_completa)
        if self.chk_filtro_bandpass.isChecked():
            filt = aplicar_filtro_bandpass_seguro(ref, fs_equip, lowcut=self.filtro_lowcut,
                                                  highcut=self.filtro_highcut, order=self.filtro_ordem)
        else:
            filt = ref
        util = filt[-pts_equip:, :]
        if util.shape[0] != pts_saida:
            util = resample(util, pts_saida, axis=0)
        return normalizar_zscore_2d(util)

    def _registrar_marcacao(self, start_idx, end_idx, classe_pred, classe_real):
        nova = [int(start_idx), int(end_idx), int(classe_pred), int(classe_real)]
        if nova[1] <= nova[0] or nova in self.marcacoes:
            return False
        eh_base = (nova[3] == 99)
        for m in reversed(self.marcacoes):
            if (m[3] == 99) == eh_base:
                if nova[0] < m[1]:
                    return False
                break
        self.marcacoes.append(nova)
        return True

    def processar_epoca_ia(self, label_real, is_fecho_trial=False, is_test_only=False, is_guard_band=False):
        if self.paradigma_win is None:
            return

        estado_par = getattr(self.paradigma_win, 'estado_atual', None)

        if label_real == 99:
            if estado_par != "REPOUSO":
                return
        elif is_fecho_trial:
            if estado_par != "FEEDBACK_FINAL":
                return
        elif estado_par in ("STANDBY", "CONCLUIDO", "PAUSA_TECNICA", "FEEDBACK_FINAL"):
            return

        fs_equip = self.spin_fs.value()
        fs_ia = self.spin_fs_modelo.value()
        pts_ia = self.spin_shape_time.value()
        pts_reais = int(pts_ia * (fs_equip / float(fs_ia))) if fs_equip != fs_ia else pts_ia

        margem_filtro_pts = min(int(fs_equip * 2.0), max(0, int(getattr(self.aquisicao, 'amostras_validas', 0)) - pts_reais))

        # 1. BASELINE DE REPOUSO
        if label_real == 99:
            if self.salvar_dados:
                t_repouso_s = (self.paradigma_win.configs.get('t_repouso', 2500) / 1000.0) if self.paradigma_win else 2.5
                pts_rep_equip = int(round(t_repouso_s * fs_equip))
                pts_rep_saida = int(round(t_repouso_s * fs_ia))
                end_idx = len(self.dados_guardados)
                start_idx = end_idx - pts_rep_equip
                ult_fim_trial = next((m[1] for m in reversed(self.marcacoes) if m[3] != 99), 0)
                tol = int(0.1 * fs_equip)
                if pts_rep_equip >= 20 and start_idx >= 0 and start_idx >= ult_fim_trial - tol:
                    norm_base = self._epoca_duracao_real(pts_rep_equip, pts_rep_saida)
                    if norm_base is not None and self._registrar_marcacao(start_idx, end_idx, 99, 99):
                        self.cofre_baseline_repouso.append(norm_base)
            return

        # 2. JANELA DESLIZANTE EM TEMPO REAL (DURANTE A AÇÃO)
        if not is_fecho_trial:
            total_ler = pts_reais + margem_filtro_pts
            dados_brutos_amplos = self.aquisicao.pegar_canais_especificos(self.canais_ia)[-total_ler:, :].copy()
            if dados_brutos_amplos.shape[0] < pts_reais:
                return

            tipo_ref = self.combo_referencia.currentIndex()
            fonte_completa = getattr(self.aquisicao, 'raw_data', self.aquisicao.current_data)
            dados_sem_dc = dados_brutos_amplos - np.mean(dados_brutos_amplos, axis=0, keepdims=True)
            dados_ref_amplos = self.aplicar_rereferenciamento(dados_sem_dc, self.canais_ia, tipo_ref, matriz_completa=fonte_completa)

            if self.chk_filtro_bandpass.isChecked():
                dados_filt_amplos = aplicar_filtro_bandpass_seguro(
                    dados_ref_amplos, fs_equip,
                    lowcut=self.filtro_lowcut,
                    highcut=self.filtro_highcut,
                    order=self.filtro_ordem
                )
            else:
                dados_filt_amplos = dados_ref_amplos

            janela_util = dados_filt_amplos[-pts_reais:, :]
            if fs_equip != fs_ia or janela_util.shape[0] != pts_ia:
                janela_util = resample(janela_util, pts_ia, axis=0)
            dados_norm = normalizar_zscore_2d(janela_util)

            ms_decorridos_acao = self._relogio_estado_acao.elapsed()
            janela_ms_modelo = (pts_ia / float(max(1, fs_ia))) * 1000.0
            janela_pura_acao = (ms_decorridos_acao >= janela_ms_modelo * 0.75)

            if is_test_only:
                self.buffer_dados_teste.append(dados_norm)
                self.buffer_labels_teste.append(label_real)
            elif (not is_guard_band) and janela_pura_acao and not getattr(self.paradigma_win, 'cue_locked_ativo', False):
                self.buffer_dados_treino.append(dados_norm)
                self.buffer_labels_treino.append(label_real)
                self.buffer_grupos_treino.append(len(self.historico_trials_real))

            tag_janela = None
            if int(label_real) in self.cofre_janelas_ia:
                self.cofre_janelas_ia[int(label_real)].append((dados_norm, is_test_only))
                tag_janela = (int(label_real), len(self.cofre_janelas_ia[int(label_real)]) - 1)

            modo_sessao = self.paradigma_win.configs.get('modo_sessao', 0) if self.paradigma_win else 0
            if modo_sessao == 2:
                nomes = self.obter_nomes_classes()
                prob_fake = [0.05] * len(nomes)
                if label_real < len(prob_fake):
                    prob_fake[label_real] = 0.90
                else:
                    prob_fake[0] = 0.90
                self.receber_resposta_ia(label_real, prob_fake, False, label_real, is_test_only, tag_janela)
            else:
                if self.worker_ia and self.worker_ia.rodando:
                    self.worker_ia.pedir_predicao(np.array([dados_norm], dtype=np.float32), False, label_real, is_test_only, tag_janela)
                else:
                    nomes = self.obter_nomes_classes()
                    n_c = max(2, len(nomes))
                    p_rand = np.random.dirichlet(np.ones(n_c)).tolist()
                    self.receber_resposta_ia(int(np.argmax(p_rand)), p_rand, False, label_real, is_test_only, tag_janela)
            return

        # 3. FECHO DO TRIAL: ÉPOCA DA AÇÃO + RAMPA ATÉ 100% FECHADA + TRAVA DE 500ms
        if is_fecho_trial:
            nomes = self.obter_nomes_classes()
            taxa_acerto = 0.0
            classe_mais_votada_idx = int(label_real)
            acertou_trial_tela = False

            dec_cue = getattr(self, 'decisao_cue', None)
            if dec_cue is not None and getattr(self.paradigma_win, 'cue_locked_ativo', False):
                preds_trial = dec_cue['preds']
            else:
                dec_cue = None
                preds_trial = self.gravador_trial_preds

            if len(preds_trial) > 0:
                acertos = preds_trial.count(label_real)
                total_janelas = len(preds_trial)
                taxa_acerto = (acertos / total_janelas) * 100.0
                nome_alvo = nomes[label_real].upper() if label_real < len(nomes) else str(label_real)

                if dec_cue is not None:
                    classe_mais_votada_idx = int(np.argmax(dec_cue['prob_media']))
                    acertou_trial_tela = (classe_mais_votada_idx == int(label_real))
                    if acertou_trial_tela:
                        status, cor = "✅ ACERTO", Tema.OK
                    else:
                        nome_mais_votado = nomes[classe_mais_votada_idx].upper() if classe_mais_votada_idx < len(nomes) else str(classe_mais_votada_idx)
                        status, cor = f"❌ ERRO (Previu: {nome_mais_votado})", Tema.ERRO
                elif taxa_acerto >= 50.0:
                    classe_mais_votada_idx = int(label_real)
                    acertou_trial_tela = True
                    status, cor = "✅ ACERTO", Tema.OK
                else:
                    contagens = {c: preds_trial.count(c) for c in set(preds_trial)}
                    classe_mais_votada_idx = max(contagens, key=contagens.get)
                    acertou_trial_tela = False
                    nome_mais_votado = nomes[classe_mais_votada_idx].upper() if classe_mais_votada_idx < len(nomes) else str(classe_mais_votada_idx)
                    status, cor = f"❌ ERRO (Previu: {nome_mais_votado})", Tema.ERRO

                fase_atual_str = self.paradigma_win.fase_atual if self.paradigma_win else "TESTE"
                self.historico_trials_real.append({
                    'fase': fase_atual_str,
                    'alvo': int(label_real),
                    'pred_final': int(classe_mais_votada_idx),
                    'acertou_tela': acertou_trial_tela,
                    'dominancia': taxa_acerto,
                    'acertos_janelas': acertos,
                    'total_janelas': total_janelas
                })

                num_trial = len(self.historico_trials_real)
                msg = f"Trial {num_trial} [{fase_atual_str} | Alvo: {nome_alvo}] -> {status} ({acertos}/{total_janelas}) | Dom: {taxa_acerto:.0f}%" + (" | TTA cue-locked" if dec_cue is not None else "")
                self.telemetry.log_trial(msg, cor)
                print(f"[RESULTADO TRIAL] {msg}")

                if self.worker_ia:
                    while not self.worker_ia.fila_predicao.empty():
                        try:
                            self.worker_ia.fila_predicao.get_nowait()
                        except queue.Empty:
                            break

                nome_vencedor = (
                    nomes[classe_mais_votada_idx].lower()
                    if 0 <= classe_mais_votada_idx < len(nomes)
                    else ""
                )

                # Define o alvo 100% fechado na mão vencedora; o timer de 30ms fecha de forma
                # gradual até 100% e, quando atingir 1.0, segura por 500 ms antes de abrir no REPOUSO
                if "esquerda" in nome_vencedor or "left" in nome_vencedor:
                    self.fechamento_alvo_esq = 1.0
                    self.fechamento_alvo_dir = 0.0
                    self._vencedor_aguardando_100 = "ESQUERDA"
                    if self.paradigma_win and isinstance(self.paradigma_win.widget_feedback, CubeFeedbackWidget):
                        self.paradigma_win.widget_feedback.forcar_decisao("ESQUERDA", 1.0)
                elif "direita" in nome_vencedor or "right" in nome_vencedor:
                    self.fechamento_alvo_esq = 0.0
                    self.fechamento_alvo_dir = 1.0
                    self._vencedor_aguardando_100 = "DIREITA"
                    if self.paradigma_win and isinstance(self.paradigma_win.widget_feedback, CubeFeedbackWidget):
                        self.paradigma_win.widget_feedback.forcar_decisao("DIREITA", 1.0)
                else:
                    self.fechamento_alvo_esq = 0.0
                    self.fechamento_alvo_dir = 0.0
                    self._vencedor_aguardando_100 = "REPOUSO"

                modo_sessao = self.paradigma_win.configs.get('modo_sessao', 0) if self.paradigma_win else 0
                modo_tl = self.paradigma_win.configs.get('tl_momento', 0) if self.paradigma_win else 0
                filtro_tl = self.paradigma_win.configs.get('tl_filtro', 0) if self.paradigma_win else 0

                if modo_sessao == 0 and modo_tl == 1 and len(self.buffer_dados_treino) > 0:
                    pode_treinar = not (filtro_tl == 1 and not acertou_trial_tela)
                    if pode_treinar and self.worker_ia:
                        self.ocorreu_transfer_learning = True
                        self.worker_ia.iniciar_transfer_learning(self.buffer_dados_treino.copy(), self.buffer_labels_treino.copy(),
                                                                 self.buffer_grupos_treino.copy(), continuo=True)
                    self.buffer_dados_treino.clear()
                    self.buffer_labels_treino.clear()
                    self.buffer_grupos_treino.clear()
            else:
                self.fechamento_alvo_esq = 0.0
                self.fechamento_alvo_dir = 0.0
                self._vencedor_aguardando_100 = "REPOUSO"

            if self.salvar_dados:
                t_acao_s = (self.paradigma_win.configs.get('t_acao', 3000) / 1000.0) if self.paradigma_win else 3.0
                pts_acao_equip = int(round(t_acao_s * fs_equip))
                pts_acao_saida = int(round(t_acao_s * fs_ia))
                end_idx = len(self.dados_guardados)
                start_idx = end_idx - pts_acao_equip
                if start_idx >= 0:
                    epoca_acao = self._epoca_duracao_real(pts_acao_equip, pts_acao_saida)
                    registrou = self._registrar_marcacao(start_idx, end_idx, int(classe_mais_votada_idx), int(label_real))
                    if registrou and epoca_acao is not None and int(label_real) in self.cofre_epocas_estendidas_1_3:
                        self.cofre_epocas_estendidas_1_3[int(label_real)].append({
                            'epoca_estendida': epoca_acao,
                            'pred_trial': int(classe_mais_votada_idx),
                            'acertou': acertou_trial_tela
                        })

    def receber_resposta_ia(self, pred, prob, is_training, label_real, is_test_only, tag=None):
        nomes = self.obter_nomes_classes()
        if not prob:
            return

        raw_max_idx = int(np.argmax(prob))
        if tag is not None:
            self.preds_janelas_cofre[tag] = raw_max_idx
        nome_raw = nomes[raw_max_idx][:3].upper() if raw_max_idx < len(nomes) else f"C{raw_max_idx}"

        if is_test_only:
            nome_raw = f"{nome_raw}*"
            self.preds_online_teste.append(raw_max_idx)

        self.trial_predicts_log.append(nome_raw)
        self.historico_probs.append(prob)

        pesos_cfg = self.paradigma_win.configs.get('pesos_wma', [1.0]) if (self.paradigma_win and hasattr(self.paradigma_win, 'configs')) else [1.0]
        if len(self.historico_probs) > len(pesos_cfg):
            self.historico_probs.pop(0)

        pesos_atuais = pesos_cfg[-len(self.historico_probs):]
        soma_pesos = sum(pesos_atuais)
        pesos_atuais = [p / soma_pesos for p in pesos_atuais] if soma_pesos > 0 else [1.0 / len(self.historico_probs)] * len(self.historico_probs)

        wma_prob = [0.0] * len(prob)
        for i, h_prob in enumerate(self.historico_probs):
            for c in range(len(h_prob)):
                wma_prob[c] += h_prob[c] * pesos_atuais[i]

        max_val = max(wma_prob)
        max_idx = wma_prob.index(max_val)
        nome_predito = nomes[max_idx].lower() if max_idx < len(nomes) else "indefinido"

        self.gravador_trial_preds.append(max_idx)
        self.gravador_trial_probs.append(max_val)

        comando_movimento = "CENTRO"
        ord_wma = sorted(wma_prob, reverse=True)
        margem_wma = ord_wma[0] - (ord_wma[1] if len(ord_wma) > 1 else 0.0)
        if max_val >= 0.48 and (FEEDBACK_MODO != "AC" or margem_wma >= ZONA_MORTA_CUBO):
            if "esquerda" in nome_predito or "left" in nome_predito:
                comando_movimento = "ESQUERDA"
            elif "direita" in nome_predito or "right" in nome_predito:
                comando_movimento = "DIREITA"

        epocas_puladas = self.worker_ia.epocas_puladas if self.worker_ia else 0
        self.telemetry.update_telemetry(self.trial_predicts_log, wma_prob, nomes, epocas_puladas)

        # Não permite que janelas atrasadas mexam nas mãos após a decisão TTA ou fora da ACAO
        if self.paradigma_win is None or self.paradigma_win.estado_atual != "ACAO":
            return
        if self.feedback_congelado and getattr(self.paradigma_win, 'cue_locked_ativo', False):
            return

        p_left, p_right, p_rest = self._mapear_probs_feedback(wma_prob)

        if self.paradigma_win.isVisible() and self.paradigma_win.widget_feedback:
            if isinstance(self.paradigma_win.widget_feedback, CubeFeedbackWidget):
                self.paradigma_win.widget_feedback.set_decision(comando_movimento, confianca=max_val)
            elif isinstance(self.paradigma_win.widget_feedback, GaugeWidget):
                self.paradigma_win.widget_feedback.set_probabilities(p_left, p_right, p_rest)

        self.gauge.set_probabilities(p_left, p_right, p_rest)

        texto_pred = nomes[max_idx].upper() if max_idx < len(nomes) else f"CLASSE {max_idx}"
        self.lbl_predicao.setText(texto_pred)
        if comando_movimento == "ESQUERDA":
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.ESQUERDA))
        elif comando_movimento == "DIREITA":
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.DIREITA))
        else:
            self.lbl_predicao.setStyleSheet(estilo_status(Tema.REPOUSO))

        # Define apenas o ALVO de fechamento; o timer de 30ms interpola suavemente até 100%
        self._confianca_acao_atual = max_val
        if comando_movimento == "ESQUERDA":
            self.fechamento_alvo_esq = 1.0
            self.fechamento_alvo_dir = 0.0
        elif comando_movimento == "DIREITA":
            self.fechamento_alvo_esq = 0.0
            self.fechamento_alvo_dir = 1.0
        else:
            self.fechamento_alvo_esq = 0.0
            self.fechamento_alvo_dir = 0.0

    def _ao_concluir_treino_worker(self, sucesso, mensagem):
        if sucesso:
            self.telemetry.log_trial(f"🧠 [TL OK] {mensagem}", Tema.OK)
        else:
            self.telemetry.log_trial(f"⚠️ [FALHA TL] {mensagem}", Tema.ERRO)
            self.lbl_fase.setText("ERRO NO TRANSFER LEARNING (Ver Console)")
            self.lbl_fase.setStyleSheet(estilo_status(Tema.ERRO))

    def iniciar_pausa_tecnica(self):
        self.lbl_fase.setText("A TREINAR MODELO (PAUSA TÉCNICA)...")
        self.lbl_fase.setStyleSheet(estilo_status(Tema.ALERTA))

        modo_sessao = self.paradigma_win.configs.get('modo_sessao', 0) if self.paradigma_win else 0
        modo_tl = self.paradigma_win.configs.get('tl_momento', 0) if self.paradigma_win else 0

        if self.worker_ia and modo_sessao == 0 and modo_tl == 0 and len(self.buffer_dados_treino) > 0:
            self.ocorreu_transfer_learning = True
            self.worker_ia.sinal_treino_concluido.connect(self.retornar_da_pausa)
            self.worker_ia.iniciar_transfer_learning(self.buffer_dados_treino.copy(), self.buffer_labels_treino.copy(),
                                                     self.buffer_grupos_treino.copy(), continuo=False)
            self.buffer_dados_treino.clear()
            self.buffer_labels_treino.clear()
            self.buffer_grupos_treino.clear()
        else:
            QtCore.QTimer.singleShot(2000, lambda: self.retornar_da_pausa(True, "Pausa concluída."))

    def retornar_da_pausa(self, sucesso=True, msg=""):
        if self.worker_ia:
            try:
                self.worker_ia.sinal_treino_concluido.disconnect(self.retornar_da_pausa)
            except TypeError:
                pass

        if sucesso:
            self.lbl_fase.setText("A RETOMAR: TESTE PRÁTICO")
            self.lbl_fase.setStyleSheet(estilo_status(Tema.OK))
        else:
            self.lbl_fase.setText(f"TESTE PRÁTICO (Aviso TL: {msg})")
            self.lbl_fase.setStyleSheet(estilo_status(Tema.ALERTA))

        if self.paradigma_win:
            self.paradigma_win.retomar_paradigma()

    def finalizar_sessao(self):
        self.lbl_fase.setText("SESSÃO CONCLUÍDA")
        self.btn_iniciar_ia.setEnabled(True)
        self.btn_iniciar_ia.setText("▶ PASSO 2: INICIAR SESSÃO")

        self.fechamento_alvo_esq = 0.0
        self.fechamento_alvo_dir = 0.0
        self._vencedor_aguardando_100 = None
        if self.unity:
            self.unity.send("CUE_REST")

        if self.salvar_dados:
            self.janela_final = DialogoFimSessao(self.model, self, self.ocorreu_transfer_learning)
            self.janela_final.finished.connect(self.resetar_interface_pos_sessao)
            self.janela_final.show()
        else:
            QMessageBox.information(self, "Fim", "Sessão concluída (Opção de guardar dados desmarcada).")
            self.resetar_interface_pos_sessao()

    def abrir_arquivo_csv(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Abrir Arquivo Offline', '', "Arquivos CSV (*.csv)")
        if fname:
            try:
                df = pd.read_csv(fname, comment='%')
                colunas_str = [str(c).strip() for c in df.columns]

                eletrodos_conhecidos = set([c.upper() for c in self.canais_ia_default] + list(SINONIMOS_ELETRODOS.keys()) + ['CZ', 'FZ', 'PZ', 'A1', 'A2', 'M1', 'M2'])
                cols_eletrodos = [c for c in colunas_str if c.upper() in eletrodos_conhecidos]

                if len(cols_eletrodos) >= 1:
                    self.dados_arquivo = df[cols_eletrodos].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
                    self.aquisicao.channels = {nome: idx for idx, nome in enumerate(cols_eletrodos)}
                else:
                    df_num = df.select_dtypes(include=[np.number])
                    if df_num.shape[1] > self.n_channels:
                        self.dados_arquivo = df_num.iloc[:, 1:self.n_channels + 1].values
                    else:
                        self.dados_arquivo = df_num.iloc[:, :self.n_channels].values

                if self.dados_arquivo.shape[1] < self.n_channels:
                    pad = np.zeros((self.dados_arquivo.shape[0], self.n_channels - self.dados_arquivo.shape[1]))
                    self.dados_arquivo = np.hstack((self.dados_arquivo, pad))

                self.ponteiro_arquivo = 0
                self.aquisicao.amostras_validas = 0
                self.radio_csv.setChecked(True)
                QMessageBox.information(
                    self, "CSV Carregado",
                    f"Arquivo carregado com sucesso!\nAmostras: {len(self.dados_arquivo)} | Canais: {self.dados_arquivo.shape[1]}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Erro ao abrir CSV", f"Não foi possível ler o CSV:\n{e}")

    def conectar_Unity(self):
        try:
            if self.unity is not None and hasattr(self.unity, 'close'):
                self.unity.close()

            self.unity = UnitySenderSeguro(port=PORTA_UNITY if 'PORTA_UNITY' in globals() else 5555)
            print("[DEBUG] Sender usado:", type(self.unity).__name__)
            self.unity.send("CONNECTED")
            self._ultimo_envio_unity = (None, None)
            self._enviar_pesos_unity(forcar=True)

            if hasattr(self, 'paradigma_win') and self.paradigma_win is not None:
                self.paradigma_win.unity = self.unity
                self.paradigma_win.unity_sender = self.unity
                self.paradigma_win.configs['usar_unity'] = True

            self.lbl_unity.setText("Ligado (Porta 5555)")
            self.lbl_unity.setStyleSheet(estilo_status(Tema.OK))

        except Exception as e:
            self.lbl_unity.setText("Erro ZMQ")
            self.lbl_unity.setStyleSheet(estilo_status(Tema.ERRO))
            QMessageBox.warning(self, "Erro Unity", f"Falha ao iniciar servidor ZMQ na porta 5555:\n{e}")

    def conectar_placa(self):
        protocolo_escolhido = self.combo_protocolo.currentText()
        self.lbl_placa.setText(f'A procurar {protocolo_escolhido}...')
        self.lbl_placa.setStyleSheet(estilo_status(Tema.ALERTA))
        self.btn_placa.setEnabled(False)
        QApplication.processEvents()

        self.aquisicao = Aquisicao(
            len_data=self.len_data,
            num_canais=self.spin_shape_ch.value(),
            xlim_FFT=self.x_size // 2,
            smooth_factor=self.fft_smooth_factor,
            protocolo=protocolo_escolhido
        )
        self.aquisicao.fs = float(self.spin_fs.value())

        self.aquisicao.conectar()
        self.btn_placa.setEnabled(True)

        if self.aquisicao.conectado:
            srate_real = getattr(self.aquisicao, 'srate_lsl_detectada', getattr(self.aquisicao, 'fs_real', None))
            if srate_real and int(round(srate_real)) != self.spin_fs.value():
                srate_int = int(round(srate_real))
                print(f"[INFO LSL] Ajustando frequência do equipamento de {self.spin_fs.value()}Hz para {srate_int}Hz (Real da placa).")
                self.spin_fs.setValue(srate_int)

            self.lbl_placa.setText(f'{protocolo_escolhido} Ligado ({self.spin_fs.value()} Hz)')
            self.lbl_placa.setStyleSheet(estilo_status(Tema.OK))
            self.radio_placa.setChecked(True)

            idx_mapa = self.combo_mapa_txt.currentIndex()
            pasta_script = os.path.dirname(os.path.abspath(__file__))
            if idx_mapa == 1:
                try:
                    self.aquisicao.channel_labels_by_file(os.path.join(pasta_script, 'mapa_openbci_16.txt'))
                except Exception as e:
                    print(f"Erro ao forçar TXT OpenBCI: {e}")
            elif idx_mapa == 2:
                try:
                    self.aquisicao.channel_labels_by_file(os.path.join(pasta_script, 'mapa_curry_64.txt'))
                except Exception as e:
                    print(f"Erro ao forçar TXT Curry: {e}")

            if self.aquisicao.channels:
                self.canais_base = [f"CH {i+1}" for i in range(128)]
                for label, idx in self.aquisicao.channels.items():
                    if 0 <= idx < 128:
                        self.canais_base[idx] = label

                self.canais = self.canais_base[:self.n_channels]
                if hasattr(self, 'ch_texts'):
                    for i, txt in enumerate(self.ch_texts):
                        if i < self.n_channels:
                            txt.set_text(self.canais[i])
        else:
            self.lbl_placa.setText(f'Falha {protocolo_escolhido}')
            self.lbl_placa.setStyleSheet(estilo_status(Tema.ERRO))

    def abrir_modelo(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Abrir Modelo IA (.h5)', '', "Model files (*.h5)")
        if not fname:
            return
        try:
            self.model = load_model(fname)
            self.caminho_modelo_carregado = os.path.basename(fname)
            self.pesos_iniciais_modelo = [w.copy() for w in self.model.get_weights()]

            in_shape = getattr(self.model, 'input_shape', None)
            out_shape = getattr(self.model, 'output_shape', None)

            if not isinstance(in_shape, tuple) or len(in_shape) != 3:
                QMessageBox.critical(self, "Modelo Inválido", f"O modelo precisa ter entrada 3D (Batch, Tempo, Canais). Recebido: {in_shape}")
                self.model = None
                return

            pts_modelo = int(in_shape[1])
            ch_modelo = int(in_shape[2])
            self.spin_shape_time.setValue(pts_modelo)

            if len(self.canais_ia) != ch_modelo:
                if ch_modelo == 16:
                    self.canais_ia = self.canais_ia_default.copy()
                else:
                    self.canais_ia = self.canais_base[:ch_modelo]
                QMessageBox.information(
                    self, "Ajuste de Canais da IA",
                    f"O modelo exige {ch_modelo} canais e {pts_modelo} pontos temporais.\n"
                    f"Lista de canais da IA ajustada automaticamente ({len(self.canais_ia)} canais)."
                )

            shape_info = f"IN: ({pts_modelo}, {ch_modelo}) | OUT: {out_shape}"
            self.modelo_infos.setText(shape_info)
            self.modelo_infos.setStyleSheet(estilo_status(Tema.OK))

            n_out = int(out_shape[1]) if (isinstance(out_shape, tuple) and len(out_shape) > 1 and out_shape[1] is not None) else 1
            self.clear_class_ui()

            if n_out == 1:
                self.model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
                self.combo_tipo_modelo.setCurrentIndex(1)
                self.add_class_ui("Mão Esquerda")
                self.add_class_ui("Mão Direita")
                num_classes_worker = 2
            else:
                self.model.compile(optimizer=Adam(1e-4), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                self.combo_tipo_modelo.setCurrentIndex(0)
                nomes_padrao = ["Mão Esquerda", "Mão Direita", "Repouso"]
                for i in range(n_out):
                    nome_sugerido = nomes_padrao[i] if i < len(nomes_padrao) else f"Classe {i}"
                    self.add_class_ui(nome_sugerido)
                num_classes_worker = n_out

            if self.worker_ia:
                self.worker_ia.parar()
                self.worker_ia.wait()

            is_binary = (n_out == 1)
            self.worker_ia = WorkerIA(self.model, is_binary, num_classes=num_classes_worker)
            self.worker_ia.sinal_predicao.connect(self.receber_resposta_ia)
            self.worker_ia.sinal_treino_concluido.connect(self._ao_concluir_treino_worker)
            self.worker_ia.start()

        except Exception as e:
            QMessageBox.critical(self, "Erro ao Carregar Modelo", f"Falha ao carregar o arquivo .h5:\n{e}")

    def closeEvent(self, event):
        if self.worker_ia:
            self.worker_ia.parar()
            self.worker_ia.wait()
        if self.unity and hasattr(self.unity, 'close'):
            self.unity.close()
        event.accept()


