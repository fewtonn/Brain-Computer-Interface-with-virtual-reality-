"""Configuration and end-of-session scientific export dialogs (CSV, EDF+, metrics)."""

from datetime import datetime
import json
import os
import shutil

import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.acquisition import SINONIMOS_ELETRODOS
from src.edf_export import salvar_edf_mais, sanitizar_marcacoes
from src.gui.theme import Tema, estilo_status


# =============================================================================
# DIÁLOGO DE SELEÇÃO DE CANAIS PARA IA
# =============================================================================
class DialogoSelecaoCanaisIA(QDialog):
    def __init__(self, canais_disponiveis, canais_selecionados_atuais):
        super().__init__()
        self.setWindowTitle("Configurar Canais para IA")
        self.resize(360, 520)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")
        layout = QVBoxLayout(self)
        lbl = QLabel("Selecione os eletrodos que alimentam o Modelo:")
        lbl.setStyleSheet(f"font-weight: bold; color: {Tema.DIREITA};")
        layout.addWidget(lbl)

        self.lista = QListWidget()
        self.lista.setStyleSheet("background-color: #3b3b3b; color: white; font-size: 14px;")
        limpos_selecionados = [str(c).strip().upper() for c in canais_selecionados_atuais]
        for ch in canais_disponiveis:
            item = QListWidgetItem(str(ch))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            ch_up = str(ch).strip().upper()
            alt = SINONIMOS_ELETRODOS.get(ch_up, ch_up)
            if ch_up in limpos_selecionados or alt in limpos_selecionados:
                item.setCheckState(Qt.Checked)
            else:
                item.setCheckState(Qt.Unchecked)
            self.lista.addItem(item)
        layout.addWidget(self.lista)

        btn_box = QHBoxLayout()
        btn_ok = QPushButton("Aplicar")
        btn_ok.setStyleSheet("background-color: #2e7d32; font-weight: bold; padding: 8px;")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = QPushButton("Cancelar")
        btn_cancel.setStyleSheet("background-color: #c62828; font-weight: bold; padding: 8px;")
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_ok)
        btn_box.addWidget(btn_cancel)
        layout.addLayout(btn_box)

    def obter_selecionados(self):
        return [self.lista.item(i).text() for i in range(self.lista.count()) if self.lista.item(i).checkState() == Qt.Checked]


# =============================================================================
# JANELA DE CONFIGURAÇÃO DO PROTOCOLO
# =============================================================================


# =============================================================================
# EXPORTAÇÃO INTELIGENTE COM DOIS COFRES E RELATÓRIO DE MÚLTIPLAS ACURÁCIAS
# =============================================================================
class DialogoFimSessao(QDialog):
    def __init__(self, model, hub_principal, ocorreu_tl):
        super().__init__()
        self.model = model
        self.hub = hub_principal
        self.ocorreu_tl = ocorreu_tl
        self.setWindowTitle('Exportação Avançada (Dois Cofres) e Relatório Científico')
        self.resize(540, 480)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")
        self.layout = QVBoxLayout(self)

        self.label = QLabel("Sessão finalizada com sucesso!")
        self.label.setFont(QtGui.QFont('Arial', 14, QtGui.QFont.Bold))
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setStyleSheet("color: #00bcd4; margin-bottom: 10px;")
        self.layout.addWidget(self.label)

        layoutshape = QFormLayout()
        self.line_paciente = QLineEdit(self)
        self.line_paciente.setPlaceholderText("Ex: Voluntario_01")
        layoutshape.addRow("Identificação (ID):", self.line_paciente)

        layoutshape.addRow(QLabel(""))

        self.radio_tudo = QRadioButton("Guardar TODAS as Épocas (Acertos + Erros)")
        self.radio_tudo.setChecked(True)
        self.radio_acertos = QRadioButton("Guardar APENAS Acertos da IA")
        layoutshape.addRow(QLabel("1. Filtro de Exportação de Épocas:"))
        layoutshape.addRow(self.radio_tudo)
        layoutshape.addRow(self.radio_acertos)

        layoutshape.addRow(QLabel(""))

        self.chk_epocas_1_3 = QCheckBox("Exportar Épocas da Ação (duração configurada, 1 por trial)")
        self.chk_epocas_1_3.setChecked(True)
        self.chk_epocas_1_3.setStyleSheet(f"color: {Tema.OK}; font-weight: bold;")
        layoutshape.addRow(QLabel("2. Cofre para Data Augmentation (Jupyter):"))
        layoutshape.addRow(self.chk_epocas_1_3)

        self.chk_baseline = QCheckBox("Exportar Épocas de Repouso (Baseline Limpo)")
        self.chk_baseline.setChecked(True)
        self.chk_baseline.setStyleSheet(f"color: {Tema.REPOUSO}; font-weight: bold;")
        layoutshape.addRow(QLabel("3. Cofre de Descanso:"))
        layoutshape.addRow(self.chk_baseline)

        self.layout.addLayout(layoutshape)
        self.layout.addStretch()

        self.button_salvar_dados = QPushButton("💾 EXPORTAR DOIS COFRES, CSV E RELATÓRIO")
        self.button_salvar_dados.setStyleSheet("background-color: #2e7d32; font-weight: bold; padding: 15px; color: white; font-size: 14px;")
        self.button_salvar_dados.clicked.connect(self.salvar_dados)
        self.layout.addWidget(self.button_salvar_dados)

    def _matriz_continua_completa(self):
        linhas = self.hub.dados_guardados
        try:
            return np.array(linhas, dtype=np.float64)
        except ValueError:
            n_col = max(len(l) for l in linhas)
            arr = np.full((len(linhas), n_col), np.nan, dtype=np.float64)
            for i, l in enumerate(linhas):
                arr[i, :len(l)] = l
            return arr

    def _nomes_canais_export(self, n):
        base = list(getattr(self.hub, 'canais_base', []) or [])
        nomes, usados = [], {}
        for i in range(n):
            nome = str(base[i]).strip() if i < len(base) and str(base[i]).strip() else f"CH {i + 1}"
            usados[nome] = usados.get(nome, 0) + 1
            nomes.append(nome if usados[nome] == 1 else f"{nome}_{usados[nome]}")
        return nomes

    def salvar_dados(self):
        paciente = self.line_paciente.text().strip() or "Paciente_Anonimo"
        data_str = datetime.now().strftime("%Y%m%d_%H%M")
        pasta_raiz = f"Sessao_{paciente}_{data_str}"

        nomes_finais = self.hub.obter_nomes_classes()
        num_outputs = len(nomes_finais)

        fs_equip = self.hub.spin_fs.value()
        fs_ia = self.hub.spin_fs_modelo.value()
        target_time = int(self.hub.spin_shape_time.value())

        pasta_selecionada = str(QFileDialog.getExistingDirectory(self, "Selecione a Pasta Destino"))
        if not pasta_selecionada:
            return

        caminho_completo = os.path.join(pasta_selecionada, pasta_raiz)
        os.makedirs(caminho_completo, exist_ok=True)

        cabecalho_canais = ", ".join(self.hub.canais_ia)

        # COFRE 1: ÉPOCAS DA AÇÃO (DURAÇÃO CONFIGURADA)
        total_estendidas_salvas = 0
        if self.chk_epocas_1_3.isChecked():
            pasta_est = os.path.join(caminho_completo, "Cofre1_Epocas_Acao")
            os.makedirs(pasta_est, exist_ok=True)
            for cls_id, lista_itens in self.hub.cofre_epocas_estendidas_1_3.items():
                if not lista_itens:
                    continue
                nome_cls = nomes_finais[cls_id] if cls_id < num_outputs else f"Classe_{cls_id}"
                pasta_cls = os.path.join(pasta_est, f"output_{nome_cls}")
                os.makedirs(pasta_cls, exist_ok=True)
                contador = 0
                for item in lista_itens:
                    if self.radio_acertos.isChecked() and not item['acertou']:
                        continue
                    sufixo = "predita_CORRETA" if item['acertou'] else "predita_ERRADA"
                    np.savetxt(
                        os.path.join(pasta_cls, f"epoca_acao_{contador}_{sufixo}.txt"),
                        item['epoca_estendida'],
                        header=cabecalho_canais,
                        comments=''
                    )
                    contador += 1
                    total_estendidas_salvas += 1

        # COFRE 2: JANELAS DESLIZANTES DE 200 PONTOS
        pasta_janelas = os.path.join(caminho_completo, "Cofre2_Janelas_Deslizantes_IA")
        os.makedirs(pasta_janelas, exist_ok=True)
        total_janelas_cofre2 = 0
        for cls_id, lista_janelas in self.hub.cofre_janelas_ia.items():
            if not lista_janelas:
                continue
            nome_cls = nomes_finais[cls_id] if cls_id < num_outputs else f"Classe_{cls_id}"
            pasta_cls = os.path.join(pasta_janelas, f"output_{nome_cls}")
            os.makedirs(pasta_cls, exist_ok=True)
            for j, (ep_norm, _) in enumerate(lista_janelas):
                pred_j = self.hub.preds_janelas_cofre.get((cls_id, j))
                if pred_j is None:
                    sufixo = "sem_predicao"
                else:
                    sufixo = "predita_CORRETA" if int(pred_j) == int(cls_id) else "predita_ERRADA"
                np.savetxt(
                    os.path.join(pasta_cls, f"window_{j}_{sufixo}.txt"),
                    ep_norm,
                    header=cabecalho_canais,
                    comments=''
                )
                total_janelas_cofre2 += 1

        # COFRE 3: BASELINE DE REPOUSO LIMPO
        if self.chk_baseline.isChecked() and self.hub.cofre_baseline_repouso:
            pasta_baseline = os.path.join(caminho_completo, "output_BASELINE_REPOUSO")
            os.makedirs(pasta_baseline, exist_ok=True)
            for j, ep_base in enumerate(self.hub.cofre_baseline_repouso):
                np.savetxt(
                    os.path.join(pasta_baseline, f"epoch_baseline_{j}.txt"),
                    ep_base,
                    header=cabecalho_canais,
                    comments=''
                )

        # EXPORTAÇÃO DO SINAL CONTÍNUO (.CSV) E MARCAÇÕES (.TXT)
        if len(self.hub.dados_guardados) > 0:
            arr_cont = self._matriz_continua_completa()
            cols_csv = self._nomes_canais_export(arr_cont.shape[1])
            df_cont = pd.DataFrame(arr_cont, columns=cols_csv)
            df_cont.insert(0, "Sample_Index", np.arange(len(df_cont)))
            df_cont.to_csv(os.path.join(caminho_completo, f"{paciente}_EEG_Continuo.csv"), index=False)

        marcacoes_limpas = sanitizar_marcacoes(self.hub.marcacoes, len(self.hub.dados_guardados))
        n_removidas = len(self.hub.marcacoes) - len(marcacoes_limpas)
        if n_removidas > 0:
            print(f"[EXPORTAÇÃO] {n_removidas} marcação(ões) duplicada(s)/inválida(s) removida(s).")

        if len(marcacoes_limpas) > 0:
            with open(os.path.join(caminho_completo, f"{paciente}_marcacoes.txt"), "w", encoding="utf-8") as fm:
                fm.write("# start_idx, end_idx, classe_predita, classe_real\n")
                for m in marcacoes_limpas:
                    fm.write(f"{m[0]}, {m[1]}, {m[2]}, {m[3]}\n")

        # EDF+ (sinal contínuo + eventos)
        if len(self.hub.dados_guardados) > 0:
            try:
                cfg_edf = self.hub.paradigma_win.configs if self.hub.paradigma_win else {}
                t_rep_edf = cfg_edf.get('t_repouso', 2500) / 1000.0
                arr_edf = np.nan_to_num(self._matriz_continua_completa(), nan=0.0)
                salvar_edf_mais(
                    os.path.join(caminho_completo, f"{paciente}_EEG_Continuo.edf"),
                    arr_edf,
                    self._nomes_canais_export(arr_edf.shape[1]),
                    fs_equip,
                    marcacoes=marcacoes_limpas,
                    nomes_classes=nomes_finais,
                    t_repouso_s=t_rep_edf,
                    paciente_id=paciente,
                )
            except Exception as e_edf:
                print(f"[EXPORTAÇÃO] Falha ao gerar o EDF+: {e_edf}")

        # SALVAMENTO THREAD-SAFE DO MODELO ADAPTADO
        modo_sessao = self.hub.paradigma_win.configs.get('modo_sessao', 0) if self.hub.paradigma_win else 0
        if self.ocorreu_tl and self.model and modo_sessao != 2:
            caminho_modelo = os.path.join(caminho_completo, f"Modelo_Adaptado_{paciente}.h5")
            if self.hub.worker_ia:
                self.hub.worker_ia.salvar_modelo_seguro(caminho_modelo)
            else:
                self.model.save(caminho_modelo)
            mensagem_modelo = f"\n\n🤖 Modelo Adaptado Guardado:\nModelo_Adaptado_{paciente}.h5"
        else:
            mensagem_modelo = "\n\n(O modelo .h5 original foi mantido inalterado)."

        # =====================================================================
        # GERAÇÃO DO RELATÓRIO CIENTÍFICO COMPLETO (TODAS AS OPÇÕES DE ACURÁCIA)
        # =====================================================================
        cfg = self.hub.paradigma_win.configs if self.hub.paradigma_win else {}
        tl_momento = "Contínuo (Online a cada Trial)" if cfg.get('tl_momento', 0) == 1 else "Lote (Na Pausa Técnica)"
        tl_filtro = "Apenas Acertos (Dominância >= 50%)" if cfg.get('tl_filtro', 0) == 1 else "Todas as Janelas (Acertos + Erros)"
        is_bin = self.hub.worker_ia.is_binary if self.hub.worker_ia else (self.hub.combo_tipo_modelo.currentIndex() == 1)

        hist_trials = getattr(self.hub, 'historico_trials_real', [])
        trials_acao = [m for m in self.hub.marcacoes if m[3] != 99]

        acc_trials_global = None
        acc_trials_calib = None
        acc_trials_teste = None
        dom_media_global = None
        total_janelas_wma_acertadas = 0
        total_janelas_wma_avaliadas = 0

        if len(hist_trials) > 0:
            y_true_t = np.array([t['alvo'] for t in hist_trials], dtype=np.int32)
            y_pred_t = np.array([t['pred_final'] for t in hist_trials], dtype=np.int32)
            acertos_tot = sum(1 for t in hist_trials if t['acertou_tela'])
            acc_trials_global = (acertos_tot / len(hist_trials)) * 100.0
            dom_media_global = float(np.mean([t['dominancia'] for t in hist_trials]))
            total_janelas_wma_acertadas = sum(t['acertos_janelas'] for t in hist_trials)
            total_janelas_wma_avaliadas = sum(t['total_janelas'] for t in hist_trials)

            t_cal = [t for t in hist_trials if t['fase'] == "CALIBRACAO"]
            t_tst = [t for t in hist_trials if t['fase'] == "TESTE"]
            if len(t_cal) > 0:
                acc_trials_calib = (sum(1 for t in t_cal if t['acertou_tela']) / len(t_cal)) * 100.0
            if len(t_tst) > 0:
                acc_trials_teste = (sum(1 for t in t_tst if t['acertou_tela']) / len(t_tst)) * 100.0
        elif len(trials_acao) > 0:
            y_true_t = np.array([int(m[3]) for m in trials_acao], dtype=np.int32)
            y_pred_t = np.array([int(m[2]) for m in trials_acao], dtype=np.int32)
            acc_trials_global = accuracy_score(y_true_t, y_pred_t) * 100.0

        acc_janelas_wma_online = (total_janelas_wma_acertadas / total_janelas_wma_avaliadas * 100.0) if total_janelas_wma_avaliadas > 0 else None

        X_all_j, y_all_j = [], []
        for cls_id, lista_j in self.hub.cofre_janelas_ia.items():
            for ep_norm, _ in lista_j:
                X_all_j.append(ep_norm)
                y_all_j.append(cls_id)

        X_oculto = list(self.hub.buffer_dados_teste)
        y_oculto = list(self.hub.buffer_labels_teste)

        def _avaliar_conjunto_janelas(X_lista, y_lista):
            if len(X_lista) == 0 or self.model is None:
                return None
            X_arr = np.array(X_lista, dtype=np.float32)
            y_arr = np.array(y_lista, dtype=np.int32)

            if self.hub.worker_ia:
                probs_dep = self.hub.worker_ia.predict_seguro(X_arr)
            else:
                probs_dep = self.model.predict(X_arr, verbose=0)
            y_pred_dep = (probs_dep > 0.5).astype(int).flatten() if is_bin else np.argmax(probs_dep, axis=1)
            acc_dep = accuracy_score(y_arr, y_pred_dep) * 100.0

            acc_ant, y_pred_ant = None, None
            if self.ocorreu_tl and self.hub.pesos_iniciais_modelo is not None:
                if self.hub.worker_ia:
                    self.hub.worker_ia.aguardar_conclusao()
                    lock = self.hub.worker_ia._lock_modelo
                else:
                    lock = threading.Lock()
                with lock:
                    pesos_atuais = [w.copy() for w in self.model.get_weights()]
                    self.model.set_weights(self.hub.pesos_iniciais_modelo)
                    probs_ant = self.model.predict(X_arr, verbose=0)
                    self.model.set_weights(pesos_atuais)
                y_pred_ant = (probs_ant > 0.5).astype(int).flatten() if is_bin else np.argmax(probs_ant, axis=1)
                acc_ant = accuracy_score(y_arr, y_pred_ant) * 100.0

            return {
                'n': len(X_arr),
                'y_true': y_arr,
                'y_pred_depois': y_pred_dep,
                'acc_depois': acc_dep,
                'y_pred_antes': y_pred_ant,
                'acc_antes': acc_ant
            }

        res_oculto = _avaliar_conjunto_janelas(X_oculto, y_oculto)
        res_todas_janelas = _avaliar_conjunto_janelas(X_all_j, y_all_j)

        acc_online_oculto = None
        if len(y_oculto) > 0 and len(self.hub.preds_online_teste) == len(y_oculto):
            acc_online_oculto = accuracy_score(
                np.array(y_oculto, dtype=np.int32),
                np.array(self.hub.preds_online_teste, dtype=np.int32)
            ) * 100.0

        relatorio_str = "======================================================================\n"
        relatorio_str += f"RELATÓRIO CIENTÍFICO DE PESQUISA BCI (VERSÃO UNIFICADA) - {paciente}\n"
        relatorio_str += f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        relatorio_str += "======================================================================\n\n"

        # SEÇÃO 0: QUADRO RESUMO EXECUTIVO DE TODAS AS ACURÁCIAS
        relatorio_str += "[0. PAINEL RESUMO DE TODAS AS ACURÁCIAS DA SESSÃO]\n"
        relatorio_str += "----------------------------------------------------------------------\n"
        if acc_trials_global is not None:
            relatorio_str += f"1) Acurácia Oficial por Trial (Decisão do Trial na Tela):  {acc_trials_global:.2f}%\n"
        if acc_trials_calib is not None:
            relatorio_str += f"   ├─ Acurácia Trials na 1ª Fase (Calibração):           {acc_trials_calib:.2f}%\n"
        if acc_trials_teste is not None:
            relatorio_str += f"   └─ Acurácia Trials na 2ª Fase (Teste Prático):        {acc_trials_teste:.2f}%\n"
        if acc_janelas_wma_online is not None:
            relatorio_str += f"2) Acurácia das Janelas da Decisão (TTA cue-locked/WMA): {acc_janelas_wma_online:.2f}% ({total_janelas_wma_acertadas}/{total_janelas_wma_avaliadas})\n"
        if dom_media_global is not None:
            relatorio_str += f"3) Dominância Média Intra-Trial (Consistência WMA):      {dom_media_global:.2f}%\n"

        if res_oculto is not None:
            if res_oculto['acc_antes'] is not None:
                ganho_oc = res_oculto['acc_depois'] - res_oculto['acc_antes']
                sinal_oc = "+" if ganho_oc >= 0 else ""
                relatorio_str += f"4) Acurácia Teste Oculto ANTES do Transfer Learning:     {res_oculto['acc_antes']:.2f}%\n"
                relatorio_str += f"5) Acurácia Teste Oculto DEPOIS do Transfer Learning:    {res_oculto['acc_depois']:.2f}% ({sinal_oc}{ganho_oc:.2f}%)\n"
            else:
                relatorio_str += f"4) Acurácia Janelas de Teste Oculto (Sem WMA):           {res_oculto['acc_depois']:.2f}%\n"
        if acc_online_oculto is not None:
            relatorio_str += f"6) Acurácia Teste Oculto Online (Predição Instantânea):  {acc_online_oculto:.2f}%\n"

        if res_todas_janelas is not None:
            if res_todas_janelas['acc_antes'] is not None:
                ganho_all = res_todas_janelas['acc_depois'] - res_todas_janelas['acc_antes']
                sinal_all = "+" if ganho_all >= 0 else ""
                relatorio_str += f"7) Acurácia TODAS as Janelas (Cofre 2) ANTES do TL:      {res_todas_janelas['acc_antes']:.2f}%\n"
                relatorio_str += f"8) Acurácia TODAS as Janelas (Cofre 2) DEPOIS do TL:     {res_todas_janelas['acc_depois']:.2f}% ({sinal_all}{ganho_all:.2f}%)\n"
            else:
                relatorio_str += f"7) Acurácia Bruta em TODAS as Janelas (Cofre 2 s/ WMA):  {res_todas_janelas['acc_depois']:.2f}%\n"
        relatorio_str += "----------------------------------------------------------------------\n\n"

        # SEÇÃO 1: METADADOS DO MODELO E HARDWARE
        relatorio_str += "[1. INFORMAÇÕES DO MODELO DE IA E HARDWARE]\n"
        relatorio_str += f"- Arquivo do Modelo Base: {getattr(self.hub, 'caminho_modelo_carregado', 'Nenhum')}\n"
        if self.model is not None:
            in_sh = getattr(self.model, 'input_shape', 'N/A')
            out_sh = getattr(self.model, 'output_shape', 'N/A')
            loss_str = str(getattr(self.model, 'loss', 'N/A'))
            total_params = self.model.count_params() if hasattr(self.model, 'count_params') else 'N/A'
            n_layers = len(self.model.layers) if hasattr(self.model, 'layers') else 'N/A'
            relatorio_str += f"- Input Shape do Modelo: {in_sh} | Output Shape: {out_sh}\n"
            relatorio_str += f"- Função de Perda (Loss): {loss_str} | Camadas: {n_layers} | Parâmetros: {total_params}\n"
        else:
            relatorio_str += "- Modelo Keras: Nenhum modelo carregado (Sessão em modo Simulação/Sham)\n"

        relatorio_str += f"- Frequência Equipamento: {fs_equip} Hz | Frequência IA: {fs_ia} Hz\n"
        relatorio_str += f"- Canais da IA ({len(self.hub.canais_ia)}): {', '.join(self.hub.canais_ia)}\n"
        if len(self.hub.dados_guardados) > 0:
            relatorio_str += f"- Canais gravados no CSV/EDF (todos os recebidos): {len(self.hub.dados_guardados[0])}\n"
        relatorio_str += f"- Re-referenciamento Espacial: {self.hub.combo_referencia.currentText()} ({self.hub.aviso_reref_atual})\n"
        filtro_rel = f"Ativo ({self.hub.filtro_lowcut:.1f}-{self.hub.filtro_highcut:.1f} Hz | Ordem {self.hub.filtro_ordem})" if self.hub.chk_filtro_bandpass.isChecked() else "Desativado (Sinal Bruto)"
        relatorio_str += f"- Filtro Passa-Banda: {filtro_rel}\n"
        relatorio_str += f"- Normalização Aplicada: Z-Score Temporal por Janela\n"
        if cfg.get('cue_locked', False):
            relatorio_str += (f"- Decisão do Trial: TTA cue-locked (janelas terminando {cfg.get('cue_ini_ms')}-{cfg.get('cue_fim_ms')} ms após o cue, "
                              f"passo {cfg.get('cue_passo_ms', 50)} ms, latência {cfg.get('cue_lat_ms', 0)} ms). "
                              "1ª fase treina (TL) e 2ª fase testa com essas janelas.\n")
        else:
            relatorio_str += "- Decisão do Trial: WMA sobre as janelas deslizantes\n"
        relatorio_str += f"- Épocas da Ação Salvas (Cofre 1 - {cfg.get('t_acao', 3000)/1000.0:g} s = {int(round(cfg.get('t_acao', 3000)/1000.0*fs_ia))} pts a {fs_ia} Hz): {total_estendidas_salvas}\n"
        relatorio_str += f"- Janelas Deslizantes Salvas (Cofre 2 - {target_time} pts a cada {cfg.get('intervalo_pred', 250)} ms): {total_janelas_cofre2}\n"
        relatorio_str += f"- Transfer Learning Executado: {'Sim' if self.ocorreu_tl else 'Não'}\n"
        if self.ocorreu_tl:
            relatorio_str += f"  > Momento do Treino: {tl_momento}\n"
            relatorio_str += f"  > Filtro Biológico: {tl_filtro}\n"
            relatorio_str += (f"  > Ajuste Fino: {cfg.get('tl_epocas', 20)} épocas (máx. 3/trial no modo Contínuo), batch {cfg.get('tl_batch', 16)}, "
                              f"LR {cfg.get('tl_lr', 2e-4):g}, camadas: {'todas' if cfg.get('tl_camadas', 0) == 1 else '2 Dense finais'}, "
                              f"validação por trial: {cfg.get('tl_val_pct', 20)}%\n")
        relatorio_str += "\n"

        # SEÇÃO 2: DETALHAMENTO POR TRIAL COMPLETO (ACURÁCIA REAL VISTA NA TELA)
        relatorio_str += "======================================================================\n"
        relatorio_str += "[2. DESEMPENHO OFICIAL POR TRIAL COMPLETO (VOTAÇÃO WMA AO VIVO)]\n"
        relatorio_str += "======================================================================\n"

        if acc_trials_global is not None:
            relatorio_str += f"- Total de Trials Executados: {len(y_true_t)}\n"
            relatorio_str += f"- ACURÁCIA GLOBAL DE TRIALS: {acc_trials_global:.2f}% ({int(np.sum(y_true_t == y_pred_t))}/{len(y_true_t)})\n"
            if acc_janelas_wma_online is not None:
                relatorio_str += f"- Acurácia de Janelas com Filtro WMA Ao Vivo: {acc_janelas_wma_online:.2f}% ({total_janelas_wma_acertadas}/{total_janelas_wma_avaliadas})\n"
            if acc_trials_calib is not None and acc_trials_teste is not None:
                diff_f = acc_trials_teste - acc_trials_calib
                s_f = "+" if diff_f >= 0 else ""
                relatorio_str += f"- Evolução Entre Fases: Calibração = {acc_trials_calib:.2f}% ➔ Teste Prático = {acc_trials_teste:.2f}% ({s_f}{diff_f:.2f}%)\n"

            relatorio_str += "- Taxa de Acerto por Classe (Trials):\n"
            for c_id in np.unique(y_true_t):
                mask_c = (y_true_t == c_id)
                n_c_tot = int(np.sum(mask_c))
                n_c_ok = int(np.sum(y_pred_t[mask_c] == c_id))
                nome_c = nomes_finais[c_id] if c_id < len(nomes_finais) else f"Classe {c_id}"
                relatorio_str += f"  > {nome_c}: {(n_c_ok / n_c_tot)*100.0:.2f}% ({n_c_ok}/{n_c_tot} trials)\n"

            cm_trials = confusion_matrix(y_true_t, y_pred_t)
            cls_trials = np.unique(np.concatenate((y_true_t, y_pred_t)))
            nomes_trials = [nomes_finais[i] if i < len(nomes_finais) else f"Classe {i}" for i in cls_trials]
            rep_trials = classification_report(y_true_t, y_pred_t, labels=cls_trials, target_names=nomes_trials, zero_division=0)

            relatorio_str += f"\n=== MATRIZ DE CONFUSÃO POR TRIAL ===\n{cm_trials}\n\n"
            relatorio_str += "Nota: Linhas = Classe Real | Colunas = Decisão Final do Trial.\n\n"
            relatorio_str += f"=== RELATÓRIO DE CLASSIFICAÇÃO POR TRIAL ===\n{rep_trials}\n"
        else:
            relatorio_str += "Nenhum trial completo foi registrado na sessão.\n"

        # SEÇÃO 3: AVALIAÇÃO NAS JANELAS DE TESTE OCULTO (BLINDADAS COM GUARD BAND)
        relatorio_str += "\n======================================================================\n"
        relatorio_str += "[3. MÉTRICAS NAS JANELAS DE TESTE OCULTO (SEM WMA - ANTES vs DEPOIS TL)]\n"
        relatorio_str += "======================================================================\n"

        if res_oculto is not None:
            relatorio_str += f"- Janelas Blindadas Avaliadas (Últimas janelas de cada trial): {res_oculto['n']}\n"
            if acc_online_oculto is not None:
                relatorio_str += f"- Acurácia Online Instantânea (No momento da coleta): {acc_online_oculto:.2f}%\n"

            if res_oculto['acc_antes'] is not None:
                ganho_oc = res_oculto['acc_depois'] - res_oculto['acc_antes']
                sinal_oc = "+" if ganho_oc >= 0 else ""
                relatorio_str += f"- Acurácia ANTES do Transfer Learning (Modelo Base):     {res_oculto['acc_antes']:.2f}%\n"
                relatorio_str += f"- Acurácia DEPOIS do Transfer Learning (Modelo Adaptado): {res_oculto['acc_depois']:.2f}%\n"
                relatorio_str += f"- Ganho / Impacto do Transfer Learning no Teste Oculto:   {sinal_oc}{ganho_oc:.2f}%\n\n"

                cm_ant_oc = confusion_matrix(res_oculto['y_true'], res_oculto['y_pred_antes'])
                relatorio_str += f"=== MATRIZ DE CONFUSÃO TESTE OCULTO (ANTES DO TL) ===\n{cm_ant_oc}\n\n"
            else:
                relatorio_str += f"- Acurácia Cega no Teste Oculto (Sem Transfer Learning): {res_oculto['acc_depois']:.2f}%\n\n"

            cm_dep_oc = confusion_matrix(res_oculto['y_true'], res_oculto['y_pred_depois'])
            cls_oc = np.unique(np.concatenate((res_oculto['y_true'], res_oculto['y_pred_depois'])))
            nomes_oc = [nomes_finais[i] if i < len(nomes_finais) else f"Classe {i}" for i in cls_oc]
            rep_oc = classification_report(res_oculto['y_true'], res_oculto['y_pred_depois'], labels=cls_oc, target_names=nomes_oc, zero_division=0)

            titulo_oc = "=== MATRIZ DE CONFUSÃO TESTE OCULTO (DEPOIS DO TL) ===" if res_oculto['acc_antes'] is not None else "=== MATRIZ DE CONFUSÃO (TESTE OCULTO) ==="
            relatorio_str += f"{titulo_oc}\n{cm_dep_oc}\n\n"
            relatorio_str += f"=== RELATÓRIO DE CLASSIFICAÇÃO (TESTE OCULTO) ===\n{rep_oc}\n"
        else:
            relatorio_str += "Nenhuma janela de Teste Oculto separada ou nenhum modelo .h5 carregado.\n"

        # SEÇÃO 4: AVALIAÇÃO GLOBAL EM TODAS AS JANELAS DE 250ms (COFRE 2 INTEIRO)
        relatorio_str += "\n======================================================================\n"
        relatorio_str += "[4. MÉTRICAS EM TODAS AS JANELAS DA SESSÃO (COFRE 2 COMPLETO SEM WMA)]\n"
        relatorio_str += "======================================================================\n"

        if res_todas_janelas is not None:
            relatorio_str += f"- Total Geral de Janelas de 250ms Avaliadas: {res_todas_janelas['n']}\n"
            if res_todas_janelas['acc_antes'] is not None:
                ganho_all = res_todas_janelas['acc_depois'] - res_todas_janelas['acc_antes']
                sinal_all = "+" if ganho_all >= 0 else ""
                relatorio_str += f"- Acurácia Global nas Janelas ANTES do Transfer Learning:  {res_todas_janelas['acc_antes']:.2f}%\n"
                relatorio_str += f"- Acurácia Global nas Janelas DEPOIS do Transfer Learning: {res_todas_janelas['acc_depois']:.2f}%\n"
                relatorio_str += f"- Ganho Global do Transfer Learning em Todas as Janelas:   {sinal_all}{ganho_all:.2f}%\n\n"

                cm_ant_all = confusion_matrix(res_todas_janelas['y_true'], res_todas_janelas['y_pred_antes'])
                relatorio_str += f"=== MATRIZ DE CONFUSÃO TODAS AS JANELAS (ANTES DO TL) ===\n{cm_ant_all}\n\n"
            else:
                relatorio_str += f"- Acurácia Bruta Global em Todas as Janelas: {res_todas_janelas['acc_depois']:.2f}%\n\n"

            cm_dep_all = confusion_matrix(res_todas_janelas['y_true'], res_todas_janelas['y_pred_depois'])
            cls_all = np.unique(np.concatenate((res_todas_janelas['y_true'], res_todas_janelas['y_pred_depois'])))
            nomes_all = [nomes_finais[i] if i < len(nomes_finais) else f"Classe {i}" for i in cls_all]
            rep_all = classification_report(res_todas_janelas['y_true'], res_todas_janelas['y_pred_depois'], labels=cls_all, target_names=nomes_all, zero_division=0)

            titulo_all = "=== MATRIZ DE CONFUSÃO TODAS AS JANELAS (DEPOIS DO TL) ===" if res_todas_janelas['acc_antes'] is not None else "=== MATRIZ DE CONFUSÃO (TODAS AS JANELAS) ==="
            relatorio_str += f"{titulo_all}\n{cm_dep_all}\n\n"
            relatorio_str += f"=== RELATÓRIO DE CLASSIFICAÇÃO (TODAS AS JANELAS) ===\n{rep_all}\n"
        else:
            relatorio_str += "Nenhuma janela coletada no Cofre 2 ou nenhum modelo .h5 carregado.\n"

        caminho_relatorio = os.path.join(caminho_completo, "Relatorio_Sessao.txt")
        with open(caminho_relatorio, 'w', encoding='utf-8') as f:
            f.write(relatorio_str)

        QMessageBox.information(
            self, "Exportação Concluída",
            f"Métricas Científicas e Cofres gerados com sucesso!\n\nRelatório salvo em:\n{caminho_relatorio}{mensagem_modelo}"
        )
        self.accept()


