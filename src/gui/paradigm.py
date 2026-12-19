"""Motor imagery paradigm configuration and cue-driven execution dialogs."""

import json
import os
import random
from random import choice
from time import sleep, time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *

from src.gui.theme import QSS_PAINEIS, Tema, aplicar_estilo_escuro, estilo_status
from src.gui.widgets import CubeFeedbackWidget, GaugeWidget, TelemetryWidget, VisorEstimulo


class JanelaConfiguracaoParadigma(QDialog):
    def __init__(self, unity_conectado, nomes_classes, playback_mode=False):
        super().__init__()
        self.nomes_classes = nomes_classes
        self.num_classes = len(nomes_classes)
        self.playback_mode = playback_mode
        self.setWindowTitle("Configuração da Sessão BCI")
        self.resize(620, 780)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")
        layout = QVBoxLayout(self)

        lbl_titulo = QLabel("Configuração do Protocolo Experimental")
        lbl_titulo.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {Tema.DIREITA};")
        lbl_titulo.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(lbl_titulo)

        group_classes = QGroupBox("Classes Ativas na Sessão (Desmarque para isolar)")
        layout_classes = QHBoxLayout()
        self.checks_classes = []
        for i, nome in enumerate(self.nomes_classes):
            chk = QCheckBox(f"{nome} (ID: {i})")
            chk.setChecked(True)
            self.checks_classes.append(chk)
            layout_classes.addWidget(chk)
        group_classes.setLayout(layout_classes)
        layout.addWidget(group_classes)

        group_fb = QGroupBox("Feedback Visual na Tela do Paciente")
        layout_fb = QVBoxLayout()
        self.combo_fb = QComboBox()
        self.combo_fb.addItems([
            "Cubo 1D Acumulativo (Recomendado)",
            "Velocímetro (Probabilidade Instantânea)",
            "Nenhum (Modo Cego - Apenas Setas)"
        ])
        layout_fb.addWidget(self.combo_fb)
        group_fb.setLayout(layout_fb)
        layout.addWidget(group_fb)

        group_modo = QGroupBox("Modo de Operação e Coleta (Versão 19: 1/3 Pré-Estímulo Ativo)")
        layout_modo = QVBoxLayout()
        self.combo_modo_sessao = QComboBox()
        self.combo_modo_sessao.addItems([
            "Treino + Teste Prático (Com Transfer Learning)",
            "Apenas Teste / Avaliação (Sem Transfer Learning)",
            "Coleta Guiada (Sham Feedback - Movimento Perfeito para Adaptação)"
        ])
        self.combo_modo_sessao.currentIndexChanged.connect(self.toggle_modo_sessao)
        layout_modo.addWidget(self.combo_modo_sessao)

        self.chk_gravar_repouso = QCheckBox("Gravar EEG durante o Repouso (Baseline / Foco na Cruz)")
        self.chk_gravar_repouso.setChecked(True)
        self.chk_gravar_repouso.setStyleSheet(f"color: {Tema.REPOUSO}; font-weight: bold; padding-top: 4px;")
        layout_modo.addWidget(self.chk_gravar_repouso)
        group_modo.setLayout(layout_modo)
        layout.addWidget(group_modo)

        group_tempos = QGroupBox("Tempos do Protocolo & Janela Deslizante")
        form_tempos = QFormLayout()
        self.spin_aviso = QDoubleSpinBox()
        self.spin_aviso.setRange(0.5, 10.0)
        self.spin_aviso.setValue(1.5)
        self.spin_aviso.setSuffix(" s")

        self.spin_acao = QDoubleSpinBox()
        self.spin_acao.setRange(1.0, 15.0)
        self.spin_acao.setValue(3.0)
        self.spin_acao.setSuffix(" s")

        self.spin_repouso = QDoubleSpinBox()
        self.spin_repouso.setRange(1.0, 15.0)
        self.spin_repouso.setValue(2.5)
        self.spin_repouso.setSuffix(" s")

        self.spin_intervalo_pred = QSpinBox()
        self.spin_intervalo_pred.setRange(50, 1000)
        self.spin_intervalo_pred.setValue(250)
        self.spin_intervalo_pred.setSuffix(" ms")
        self.spin_intervalo_pred.valueChanged.connect(self.atualizar_pesos_dinamicos)

        form_tempos.addRow("Aviso (Cruz Preparatória - inclui 1/3 Pré-Época):", self.spin_aviso)
        form_tempos.addRow("Ação (Estímulo Motor):", self.spin_acao)
        form_tempos.addRow("Repouso (Cruz Branca):", self.spin_repouso)
        form_tempos.addRow("Intervalo de Predição:", self.spin_intervalo_pred)
        group_tempos.setLayout(form_tempos)
        layout.addWidget(group_tempos)

        self.group_pesos = QGroupBox("Pesos da Votação WMA (Ordem Cronológica: Passado ➔ Atual)")
        self.layout_pesos = QHBoxLayout()
        self.group_pesos.setLayout(self.layout_pesos)
        self.spins_pesos = []
        self.atualizar_pesos_dinamicos()
        layout.addWidget(self.group_pesos)

        group_tl = QGroupBox("Calibração, Transfer Learning e Teste Oculto Blindado")
        form_tl = QFormLayout()
        self.spin_calibracao = QSpinBox()
        self.spin_calibracao.setRange(0, 200)
        self.spin_calibracao.setValue(25)
        self.spin_calibracao.setSuffix(" épocas/classe")

        self.spin_teste = QSpinBox()
        self.spin_teste.setRange(1, 200)
        self.spin_teste.setValue(20)
        self.spin_teste.setSuffix(" épocas/classe")

        self.spin_janelas_teste = QSpinBox()
        self.spin_janelas_teste.setRange(0, 20)
        self.spin_janelas_teste.setValue(2)
        self.spin_janelas_teste.setToolTip("Separa as últimas 'X' janelas da ação (com Guard Band anti-sobreposição) para avaliação cega.")

        self.chk_cue_locked = QCheckBox("Decisão do trial só com janelas ancoradas no cue (TTA)")
        self.chk_cue_locked.setChecked(True)
        self.chk_cue_locked.setToolTip(
            "O modelo foi treinado com 1 s a partir do início do cue (deslocamentos de 0 a ~0,33 s).\n"
            "Ligado: o trial é decidido pela média das predições de janelas que terminam na faixa abaixo\n"
            "(calculadas após a faixa, sem efeito de borda do filtro). Calibração (TL) e Teste Oculto\n"
            "usam essas janelas: 1ª fase treina, 2ª fase testa. As janelas de 250 ms ficam só no feedback.")
        self.spin_cue_ini = QSpinBox()
        self.spin_cue_ini.setRange(250, 5000)
        self.spin_cue_ini.setSingleStep(50)
        self.spin_cue_ini.setValue(900)
        self.spin_cue_ini.setSuffix(" ms")
        self.spin_cue_fim = QSpinBox()
        self.spin_cue_fim.setRange(250, 5000)
        self.spin_cue_fim.setSingleStep(50)
        self.spin_cue_fim.setValue(1100)
        self.spin_cue_fim.setSuffix(" ms")
        self.spin_cue_lat = QSpinBox()
        self.spin_cue_lat.setRange(-300, 500)
        self.spin_cue_lat.setSingleStep(10)
        self.spin_cue_lat.setValue(0)
        self.spin_cue_lat.setSuffix(" ms")
        self.spin_cue_lat.setToolTip("Atraso estimado entre o cue na tela e as amostras chegarem ao programa (placa/LSL/tela). "
                                     "Positivo desloca as janelas para mais tarde.")
        self.chk_cue_locked.toggled.connect(lambda on: self.spin_janelas_teste.setEnabled(not on))
        self.spin_janelas_teste.setEnabled(False)

        self.combo_tl_momento = QComboBox()
        self.combo_tl_momento.addItems(["Lote (Apenas na Pausa Técnica)", "Contínuo (A cada Trial finalizado)"])
        self.combo_tl_filtro = QComboBox()
        self.combo_tl_filtro.addItems(["Treinar Tudo (Acertos e Erros)", "Apenas Acertos (Dominância >= 50%)"])

        form_tl.addRow("1ª Fase (Calibração):", self.spin_calibracao)
        form_tl.addRow("2ª Fase (Teste):", self.spin_teste)
        form_tl.addRow("-> Janelas de Teste Oculto:", self.spin_janelas_teste)
        form_tl.addRow(self.chk_cue_locked)
        form_tl.addRow("   Faixa da decisão: fim da janela de", self.spin_cue_ini)
        form_tl.addRow("   até", self.spin_cue_fim)
        form_tl.addRow("   Compensação de latência:", self.spin_cue_lat)
        form_tl.addRow("TL - Momento de Treino:", self.combo_tl_momento)
        form_tl.addRow("TL - Filtrar Dados:", self.combo_tl_filtro)
        nota_cue = QLabel("Instrução ao participante: começar a imagética (abrir e fechar a mão uma vez) "
                          "assim que o cue aparecer. O modelo foi treinado com 1 s de imagética a partir do cue.")
        nota_cue.setWordWrap(True)
        nota_cue.setStyleSheet("color: #bdbdbd; font-style: italic;")
        form_tl.addRow(nota_cue)
        group_tl.setLayout(form_tl)
        layout.addWidget(group_tl)

        self.group_gabarito = QGroupBox("Gabarito de Playback")
        self.group_gabarito.setVisible(self.playback_mode)
        layout_gabarito = QVBoxLayout()
        self.line_gabarito = QLineEdit()
        self.line_gabarito.setPlaceholderText("Ex: 0, 1, 0, 1")
        self.btn_carregar_gabarito = QPushButton("📂 Carregar _marcacoes.txt")
        self.btn_carregar_gabarito.clicked.connect(self.carregar_gabarito_arquivo)
        layout_gabarito.addWidget(QLabel("Sequência:"))
        layout_gabarito.addWidget(self.line_gabarito)
        layout_gabarito.addWidget(self.btn_carregar_gabarito)
        self.group_gabarito.setLayout(layout_gabarito)
        layout.addWidget(self.group_gabarito)

        group_alvos = QGroupBox("Exibir estímulos em:")
        layout_alvos = QHBoxLayout()
        self.chk_python = QCheckBox("Interface Python (2D)")
        self.chk_python.setChecked(True)
        self.chk_unity = QCheckBox("Ambiente Unity VR (3D)")
        self.chk_unity.setChecked(unity_conectado)
        self.chk_unity.setEnabled(unity_conectado)
        if not unity_conectado:
            self.chk_unity.setText("Ambiente Unity VR (Desconectado)")
        layout_alvos.addWidget(self.chk_python)
        layout_alvos.addWidget(self.chk_unity)
        group_alvos.setLayout(layout_alvos)
        layout.addWidget(group_alvos)

        layout.addStretch()
        self.btn_iniciar = QPushButton("▶ APLICAR CONFIGURAÇÕES")
        self.btn_iniciar.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; padding: 12px; font-size: 13px;")
        self.btn_iniciar.clicked.connect(self.aceitar_configuracao)
        layout.addWidget(self.btn_iniciar)

    def atualizar_pesos_dinamicos(self):
        while self.layout_pesos.count():
            child = self.layout_pesos.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        intervalo = self.spin_intervalo_pred.value()
        num_pesos = max(1, int(1000 / intervalo))
        self.spins_pesos = []
        soma_indices = sum(range(1, num_pesos + 1))
        for i in range(num_pesos):
            lbl = QLabel("Atual:" if i == num_pesos - 1 else f"T-{num_pesos - 1 - i}:")
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.05)
            sp.setValue(round((i + 1) / soma_indices, 2))
            self.layout_pesos.addWidget(lbl)
            self.layout_pesos.addWidget(sp)
            self.spins_pesos.append(sp)

    def toggle_modo_sessao(self, index):
        self.spin_calibracao.setEnabled(index == 0 or index == 2)
        if index == 1:
            self.spin_calibracao.setValue(0)

    def carregar_gabarito_arquivo(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Carregar Marcações", "", "Arquivos Texto (*.txt)")
        if fname:
            try:
                sequencia = []
                with open(fname, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip().replace('[', '').replace(']', '')
                        if not line or line.startswith('#'):
                            continue
                        parts = line.split(',')
                        if len(parts) >= 4:
                            val = int(parts[3].strip())
                            if val != 99:
                                sequencia.append(val)
                self.line_gabarito.setText(", ".join(map(str, sequencia)))
                QMessageBox.information(self, "Sucesso", "Gabarito extraído com sucesso!")
            except Exception as e:
                QMessageBox.warning(self, "Erro", f"Falha ao ler arquivo: {e}")

    def aceitar_configuracao(self):
        if not self.chk_python.isChecked() and not self.chk_unity.isChecked():
            return QMessageBox.warning(self, "Aviso", "Selecione pelo menos um local para exibir os estímulos!")

        classes_ativas = [i for i, chk in enumerate(self.checks_classes) if chk.isChecked()]
        if not classes_ativas:
            return QMessageBox.warning(self, "Aviso", "Selecione pelo menos uma classe ativa!")

        t_aviso_val = self.spin_aviso.value()
        t_acao_val = self.spin_acao.value()
        terco_acao = round(t_acao_val / 3.0, 2)
        if t_aviso_val < terco_acao:
            resp = QMessageBox.question(
                self, "Ajuste de Pré-Estímulo (1/3)",
                f"Para capturar 1/3 do tempo antes da época ({terco_acao:.2f}s) sem invadir o repouso anterior, "
                f"recomenda-se que o Aviso seja >= {terco_acao:.2f}s.\n\nDeseja ajustar o Aviso automaticamente?",
                QMessageBox.Yes | QMessageBox.No
            )
            if resp == QMessageBox.Yes:
                self.spin_aviso.setValue(terco_acao)

        gabarito_forçado = None
        if self.playback_mode:
            g_str = self.line_gabarito.text().replace(' ', '')
            if not g_str:
                return QMessageBox.warning(self, "Aviso", "O modo Playback exige a sequência de gabarito!")
            try:
                gabarito_forçado = [int(x) for x in g_str.split(',') if x != '']
                if max(gabarito_forçado) >= self.num_classes:
                    return QMessageBox.warning(self, "Erro", "O gabarito contém índices maiores que o número de classes!")
            except ValueError:
                return QMessageBox.warning(self, "Erro", "Sequência de gabarito inválida!")

        cue_locked = self.chk_cue_locked.isChecked()
        if cue_locked:
            t_acao_ms = int(self.spin_acao.value() * 1000)
            if self.spin_cue_fim.value() <= self.spin_cue_ini.value():
                return QMessageBox.warning(self, "Aviso", "A faixa da decisão cue-locked precisa ter o fim maior que o início.")
            if t_acao_ms < self.spin_cue_fim.value() + max(0, self.spin_cue_lat.value()) + 150:
                QMessageBox.information(
                    self, "Decisão cue-locked desativada",
                    "A duração da ação é curta para a faixa escolhida (precisa ser >= fim da faixa + latência + 150 ms).\n"
                    "Esta sessão usará a decisão tradicional (WMA sobre as janelas deslizantes).")
                cue_locked = False

        self.configs = {
            't_aviso': int(self.spin_aviso.value() * 1000),
            't_acao': int(self.spin_acao.value() * 1000),
            't_repouso': int(self.spin_repouso.value() * 1000),
            'rep_calibracao': self.spin_calibracao.value(),
            'rep_teste': self.spin_teste.value(),
            'usar_python': self.chk_python.isChecked(),
            'usar_unity': self.chk_unity.isChecked(),
            'nomes_classes': self.nomes_classes,
            'num_classes': self.num_classes,
            'classes_ativas': classes_ativas,
            'gabarito_forçado': gabarito_forçado,
            'tipo_feedback': self.combo_fb.currentIndex(),
            'modo_sessao': self.combo_modo_sessao.currentIndex(),
            'gravar_repouso': self.chk_gravar_repouso.isChecked(),
            'intervalo_pred': self.spin_intervalo_pred.value(),
            'pesos_wma': [sp.value() for sp in self.spins_pesos],
            'janelas_teste_oculto': self.spin_janelas_teste.value(),
            'tl_momento': self.combo_tl_momento.currentIndex(),
            'tl_filtro': self.combo_tl_filtro.currentIndex(),
            'cue_locked': cue_locked,
            'cue_ini_ms': int(self.spin_cue_ini.value()),
            'cue_fim_ms': int(self.spin_cue_fim.value()),
            'cue_passo_ms': 50,
            'cue_lat_ms': int(self.spin_cue_lat.value()),
            'cue_margem_dir_ms': 500,
            'tl_epocas': 20,
            'tl_batch': 16,
            'tl_lr': 2e-4,
            'tl_camadas': 0,
            'tl_val_pct': 20
        }
        self.accept()
        # =============================================================================
# JANELA DE EXECUÇÃO DO PARADIGMA (ESTÍMULOS E RELÓGIO DE PRECISÃO)
# =============================================================================
ALTURA_MAX_FEEDBACK = 220
FEEDBACK_VOLTA_CENTRO_REPOUSO = True
FEEDBACK_MODO = "AC"
ZONA_MORTA_CUBO = 0.12


class JanelaExecucaoParadigma(QDialog):
    sinal_extrair_dado = pyqtSignal(int, bool, bool, bool)
    sinal_iniciar_pausa = pyqtSignal()
    sessao_concluida = pyqtSignal()
    sinal_inicio_acao = pyqtSignal()
    sinal_janelas_decisao = pyqtSignal(int)
    sinal_estado_mudou = pyqtSignal(str)

    def __init__(self, configs, unity_sender=None, janela_ms_modelo=1000):
        super().__init__()
        self.configs = configs
        self.unity = unity_sender
        self.unity_sender = unity_sender
        if self.unity is not None:
            self.configs['usar_unity'] = True
        self.janela_ms_modelo = janela_ms_modelo
        self.nomes_classes = configs['nomes_classes']
        self.num_classes = configs['num_classes']
        self.gabarito_forçado = configs['gabarito_forçado']
        self.classes_ativas = configs['classes_ativas']
        self.janelas_emitidas_trial = 0

        if self.gabarito_forçado is not None:
            divisao = self.configs['rep_calibracao'] * len(self.classes_ativas)
            self.seq_calibracao = self.gabarito_forçado[:divisao]
            self.seq_teste = self.gabarito_forçado[divisao:]
        else:
            self.seq_calibracao, self.seq_teste = [], []
            for i in self.classes_ativas:
                self.seq_calibracao += [i] * configs['rep_calibracao']
                self.seq_teste += [i] * configs['rep_teste']
            random.shuffle(self.seq_calibracao)
            random.shuffle(self.seq_teste)

        self.fase_atual = "CALIBRACAO" if len(self.seq_calibracao) > 0 else "TESTE"
        self.trial_atual = 0
        self.total_fase = len(self.seq_calibracao) if self.fase_atual == "CALIBRACAO" else len(self.seq_teste)
        self.estado_atual = "STANDBY"

        self.setWindowTitle("Coleta Visual (Estímulos do Paciente)")
        self.setWindowFlags(self.windowFlags() | QtCore.Qt.WindowMaximizeButtonHint
                            | QtCore.Qt.WindowMinimizeButtonHint | QtCore.Qt.WindowCloseButtonHint)
        self.setSizeGripEnabled(True)
        self.resize(820, 620)
        self.setStyleSheet("background-color: #0b0d10; color: white;")
        layout = QVBoxLayout(self)

        self.lbl_info = QLabel("A aguardar inicialização (STANDBY)...")
        self.lbl_info.setStyleSheet("font-size: 16px; color: #8b96a1; font-weight: bold;")
        self.lbl_info.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.lbl_info)

        self.visor_estimulo = VisorEstimulo()
        self.visor_estimulo.set_estimulo("", 0, cor_cruz="white")
        layout.addWidget(self.visor_estimulo, 4)

        if self.configs['tipo_feedback'] == 0:
            self.widget_feedback = CubeFeedbackWidget()
            if FEEDBACK_MODO == "AC":
                self.widget_feedback.trava_automatica = False
                self.widget_feedback._decay_base_px_ms = 1.5 / 30.0
            self.widget_feedback.setMaximumHeight(ALTURA_MAX_FEEDBACK)
            layout.addWidget(self.widget_feedback, 1)
        elif self.configs['tipo_feedback'] == 1:
            self.widget_feedback = GaugeWidget()
            self.widget_feedback.setMaximumHeight(ALTURA_MAX_FEEDBACK)
            layout.addWidget(self.widget_feedback, 1)
        else:
            self.widget_feedback = None

        self.timer_logica = QTimer(self)
        self.timer_logica.setSingleShot(True)
        self.timer_logica.timeout.connect(self.proximo_estado)
        self.contagem_inicial = 3
        self.timer_contagem = None

        self.timer_feedback = QTimer(self)
        self.timer_feedback.timeout.connect(self.enviar_janela_deslizante)

        self.cue_locked_ativo = bool(self.configs.get('cue_locked', False))
        self.timer_decisao = QTimer(self)
        self.timer_decisao.setSingleShot(True)
        self.timer_decisao.timeout.connect(self._emitir_janelas_decisao)

    def parar_todos_timers(self):
        if self.timer_contagem is not None:
            self.timer_contagem.stop()
        self.timer_logica.stop()
        self.timer_feedback.stop()
        self.timer_decisao.stop()

    def _obter_unity_ativo(self):
        return self.unity if self.unity is not None else getattr(self, 'unity_sender', None)

    def iniciar_paradigma(self):
        self.estado_atual = "INICIO"
        self.contagem_inicial = 3
        self.timer_contagem = QTimer(self)
        self.timer_contagem.timeout.connect(self.rotina_contagem)
        self.timer_contagem.start(1000)
        self.rotina_contagem()

    def desenhar_tela(self, caminho_img, tamanho, info, cor_cruz="white", rotacao=0, cor_seta=None):
        if self.configs['usar_python']:
            self.visor_estimulo.set_estimulo(caminho_img, tamanho, cor_cruz, rotacao, cor_seta)
            self.lbl_info.setText(info)
        else:
            self.visor_estimulo.set_estimulo("", 0, cor_cruz, 0)
            self.lbl_info.setText("Transmitindo para o Unity VR...\n" + info)

    def rotina_contagem(self):
        if self.contagem_inicial > 0:
            self.desenhar_tela("", 0, f"Prepare-se... {self.contagem_inicial}", cor_cruz="white")
            self.contagem_inicial -= 1
        else:
            if self.timer_contagem:
                self.timer_contagem.stop()
            self.proximo_estado()

    def _emitir_janelas_decisao(self):
        if self.estado_atual != "ACAO":
            return
        lista_atual = self.seq_calibracao if self.fase_atual == "CALIBRACAO" else self.seq_teste
        if self.trial_atual >= len(lista_atual):
            return
        self.sinal_janelas_decisao.emit(int(lista_atual[self.trial_atual]))

    def enviar_janela_deslizante(self):
        if self.estado_atual == "ACAO":
            lista_atual = self.seq_calibracao if self.fase_atual == "CALIBRACAO" else self.seq_teste
            if self.trial_atual >= len(lista_atual):
                return
            classe_alvo = lista_atual[self.trial_atual]

            intervalo = self.configs.get('intervalo_pred', 250)
            janelas_totais_esperadas = max(1, int((self.configs['t_acao'] - (intervalo * 0.5)) / intervalo))
            janelas_teste_config = self.configs.get('janelas_teste_oculto', 2)

            janelas_sobrepostas = max(0, int(np.ceil(self.janela_ms_modelo / float(intervalo))) - 1) if janelas_teste_config > 0 else 0
            inicio_teste = max(0, janelas_totais_esperadas - janelas_teste_config)
            inicio_guard_band = max(0, inicio_teste - janelas_sobrepostas)

            is_test_only = (janelas_teste_config > 0 and self.janelas_emitidas_trial >= inicio_teste)
            is_guard_band = (not is_test_only and janelas_teste_config > 0 and self.janelas_emitidas_trial >= inicio_guard_band)

            if self.cue_locked_ativo:
                is_test_only = False
                is_guard_band = False

            self.sinal_extrair_dado.emit(classe_alvo, False, is_test_only, is_guard_band)
            self.janelas_emitidas_trial += 1

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        super().keyPressEvent(event)

    def iniciar_repouso_pos_feedback(self):
        """Chamado pela JanelaInicial assim que a mão vencedora fechou 100% e permaneceu 500 ms fechada."""
        if self.estado_atual != "FEEDBACK_FINAL":
            return
        self.timer_logica.stop()
        self.estado_atual = "REPOUSO"
        self.sinal_estado_mudou.emit("REPOUSO")

        unity_conn = self._obter_unity_ativo()
        print("[DEBUG CUE]", "usar_unity =", self.configs['usar_unity'], "| unity =", unity_conn is not None, "| comando = CUE_REST")
        if self.configs['usar_unity'] and unity_conn:
            unity_conn.send("CUE_REST")

        if self.widget_feedback:
            if isinstance(self.widget_feedback, CubeFeedbackWidget):
                self.widget_feedback.retornar_ao_centro()
            elif hasattr(self.widget_feedback, 'reset_position'):
                self.widget_feedback.reset_position()

        self.desenhar_tela("", 0, "REPOUSO (Descanso)", cor_cruz="white")
        self.timer_logica.start(self.configs['t_repouso'])

    def proximo_estado(self):
        if self.estado_atual in ["CONCLUIDO", "PAUSA_TECNICA", "STANDBY"]:
            return

        lista_atual = self.seq_calibracao if self.fase_atual == "CALIBRACAO" else self.seq_teste
        if self.trial_atual >= len(lista_atual):
            return self.finalizar_forçado()

        classe_alvo = lista_atual[self.trial_atual]
        nome_classe_alvo = self.nomes_classes[classe_alvo] if classe_alvo < len(self.nomes_classes) else f"Classe {classe_alvo}"
        nome_lower = nome_classe_alvo.lower()
        unity_conn = self._obter_unity_ativo()

        if self.estado_atual == "INICIO":
            self.estado_atual = "AVISO"
            self.sinal_estado_mudou.emit("AVISO")
            if self.widget_feedback and hasattr(self.widget_feedback, 'reset_position'):
                self.widget_feedback.reset_position()

            print("[DEBUG CUE]", "usar_unity =", self.configs['usar_unity'], "| unity =", unity_conn is not None, "| comando = CUE_CROSS")
            if self.configs['usar_unity'] and unity_conn:
                unity_conn.send("CUE_CROSS")

            self.desenhar_tela("", 0, f"FASE: {self.fase_atual} | Estímulo {self.trial_atual + 1}/{self.total_fase}", cor_cruz=Tema.REPOUSO)
            self.timer_logica.start(self.configs['t_aviso'])

        elif self.estado_atual == "REPOUSO":
            if self.configs.get('gravar_repouso', False):
                self.sinal_extrair_dado.emit(99, True, False, False)

            self.trial_atual += 1
            if self.trial_atual >= self.total_fase:
                if self.fase_atual == "CALIBRACAO":
                    self.estado_atual = "PAUSA_TECNICA"
                    self.sinal_estado_mudou.emit("PAUSA_TECNICA")
                    self.desenhar_tela("", 0, "☕ Pausa Técnica (Processando Calibração)...\nAguarde...", cor_cruz="white")
                    self.sinal_iniciar_pausa.emit()
                else:
                    self.estado_atual = "CONCLUIDO"
                    self.sinal_estado_mudou.emit("CONCLUIDO")
                    self.desenhar_tela("", 0, "✅ Sessão Concluída!", cor_cruz="white")
                    self.timer_logica.start(1500)
                    self.sessao_concluida.emit()
            else:
                self.estado_atual = "AVISO"
                self.sinal_estado_mudou.emit("AVISO")
                if self.widget_feedback and hasattr(self.widget_feedback, 'reset_position'):
                    self.widget_feedback.reset_position()

                print("[DEBUG CUE]", "usar_unity =", self.configs['usar_unity'], "| unity =", unity_conn is not None, "| comando = CUE_CROSS")
                if self.configs['usar_unity'] and unity_conn:
                    unity_conn.send("CUE_CROSS")

                self.desenhar_tela("", 0, f"FASE: {self.fase_atual} | Estímulo {self.trial_atual + 1}/{self.total_fase}", cor_cruz=Tema.REPOUSO)
                self.timer_logica.start(self.configs['t_aviso'])

        elif self.estado_atual == "AVISO":
            self.estado_atual = "ACAO"
            self.sinal_estado_mudou.emit("ACAO")
            self.janelas_emitidas_trial = 0
            self.sinal_inicio_acao.emit()

            if "esquerda" in nome_lower or "left" in nome_lower:
                img_png, rotacao_img, comando_unity, cor = "direita.png", 180, "CUE_LEFT", Tema.ESQUERDA
            elif "direita" in nome_lower or "right" in nome_lower:
                img_png, rotacao_img, comando_unity, cor = "direita.png", 0, "CUE_RIGHT", Tema.DIREITA
            elif "repouso" in nome_lower or "rest" in nome_lower:
                img_png, rotacao_img, comando_unity, cor = "repouso.png", 0, "CUE_REST", None
            else:
                img_png, rotacao_img, comando_unity, cor = "", 0, "CUE_REST", None

            print("[DEBUG CUE]", "usar_unity =", self.configs['usar_unity'], "| unity =", unity_conn is not None, "| comando =", comando_unity)
            if self.configs['usar_unity'] and unity_conn:
                unity_conn.send(comando_unity)

            self.desenhar_tela(img_png, 250, f"AÇÃO: {nome_classe_alvo}", cor_cruz="white", rotacao=rotacao_img, cor_seta=cor)
            self.timer_feedback.start(self.configs.get('intervalo_pred', 250))
            self.timer_logica.start(self.configs['t_acao'])
            if self.cue_locked_ativo:
                t_dec = int(self.configs.get('cue_fim_ms', 1100) + max(0, self.configs.get('cue_lat_ms', 0))
                            + self.configs.get('cue_margem_dir_ms', 500))
                self.timer_decisao.start(max(1, min(t_dec, int(self.configs['t_acao']) - 100)))

        elif self.estado_atual == "ACAO":
            self.timer_feedback.stop()
            self.timer_decisao.stop()

            self.estado_atual = "FEEDBACK_FINAL"
            self.sinal_estado_mudou.emit("FEEDBACK_FINAL")

            # Apura a decisão final e ordena o fechamento gradual até 100% + trava de 500 ms
            self.sinal_extrair_dado.emit(classe_alvo, True, False, False)

            # Watchdog de segurança (1800 ms) caso a rampa + 500 ms já tenham ocorrido ou sem modelo
            self.timer_logica.start(1800)

        elif self.estado_atual == "FEEDBACK_FINAL":
            self.iniciar_repouso_pos_feedback()

    def finalizar_forçado(self):
        self.parar_todos_timers()
        self.estado_atual = "CONCLUIDO"
        self.sinal_estado_mudou.emit("CONCLUIDO")
        self.desenhar_tela("", 0, "Sessão finalizada.", cor_cruz="white")
        self.sessao_concluida.emit()

    def retomar_paradigma(self):
        self.fase_atual = "TESTE"
        self.trial_atual = 0
        self.total_fase = len(self.seq_teste)
        if self.total_fase == 0:
            self.estado_atual = "CONCLUIDO"
            self.sinal_estado_mudou.emit("CONCLUIDO")
            self.desenhar_tela("", 0, "✅ Calibração finalizada.", cor_cruz="white")
            self.sessao_concluida.emit()
        else:
            self.estado_atual = "INICIO"
            self.proximo_estado()

    def closeEvent(self, event):
        self.parar_todos_timers()
        event.accept()


