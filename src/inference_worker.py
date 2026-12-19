"""Thread-safe real-time EEG inference and online multi-epoch transfer learning worker."""

import queue
import threading

import numpy as np
from PyQt5.QtCore import QElapsedTimer, QThread, pyqtSignal

try:
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical
except ImportError:
    try:
        from keras.optimizers import Adam
        from keras.utils import to_categorical
    except ImportError:
        Adam = None
        to_categorical = None


# =============================================================================
# WORKER IA - THREAD-SAFE, FILA LIMITADA E TRANSFER LEARNING MULTI-ÉPOCA
# =============================================================================
class WorkerIA(QThread):
    sinal_predicao = pyqtSignal(int, list, bool, object, bool, object)
    sinal_treino_concluido = pyqtSignal(bool, str)

    def __init__(self, model, is_binary, num_classes=2):
        super().__init__()
        self.model = model
        self.is_binary = is_binary
        self.num_classes = num_classes
        self.rodando = True
        self.fila_predicao = queue.Queue()
        self.fila_treino = queue.Queue()
        self._lock_modelo = threading.Lock()
        self._ocupado_treinando = False
        self.epocas_puladas = 0
        self.ultimo_tempo_predict_ms = 0.0
        self._relogio_predict = QElapsedTimer()
        self.tl_cfg = {'epocas': 20, 'batch': 16, 'lr': 2e-4, 'camadas': 0, 'val_pct': 20, 'paciencia': 5}
        self._tl_X, self._tl_y, self._tl_g = [], [], []

    def configurar_tl(self, cfg):
        self.tl_cfg = {
            'epocas': max(1, int(cfg.get('tl_epocas', 20))),
            'batch': max(1, int(cfg.get('tl_batch', 16))),
            'lr': float(cfg.get('tl_lr', 2e-4)),
            'camadas': int(cfg.get('tl_camadas', 0)),
            'val_pct': max(0, int(cfg.get('tl_val_pct', 20))),
            'paciencia': 5
        }
        self.resetar_replay()

    def resetar_replay(self):
        self._tl_X, self._tl_y, self._tl_g = [], [], []

    def limpar_filas(self):
        while not self.fila_predicao.empty():
            try:
                self.fila_predicao.get_nowait()
            except queue.Empty:
                break
        while not self.fila_treino.empty():
            try:
                self.fila_treino.get_nowait()
            except queue.Empty:
                break
        self.resetar_replay()
        self.epocas_puladas = 0

    def restaurar_pesos_base(self, pesos_iniciais):
        if pesos_iniciais is None or self.model is None:
            return
        self.aguardar_conclusao()
        with self._lock_modelo:
            for layer in getattr(self.model, 'layers', []):
                layer.trainable = True
            self.model.set_weights([w.copy() for w in pesos_iniciais])
            loss = 'binary_crossentropy' if self.is_binary else 'sparse_categorical_crossentropy'
            self.model.compile(optimizer=Adam(1e-4), loss=loss, metrics=['accuracy'])

    def _definir_camadas_treinaveis(self, modo):
        camadas = list(getattr(self.model, 'layers', []))
        idx_dense = [i for i, l in enumerate(camadas) if l.__class__.__name__ == 'Dense']
        todas = (modo == 1) or not idx_dense
        finais = set(idx_dense[-2:])
        for i, l in enumerate(camadas):
            l.trainable = True if (todas or i in finais) else False
        return "todas as camadas" if todas else f"{len(finais)} Dense finais"

    def _treinar_tl(self, X_lista, y_lista, g_lista, continuo):
        cfg = self.tl_cfg
        n_novas = len(X_lista)
        if g_lista is None or len(g_lista) != n_novas:
            g_lista = [-1] * n_novas
        self._tl_X.extend(X_lista)
        self._tl_y.extend(y_lista)
        self._tl_g.extend(g_lista)

        X = np.array(self._tl_X, dtype=np.float32)
        y_int = np.array(self._tl_y, dtype=np.int32)
        g = np.array(self._tl_g, dtype=np.int64)
        y = self._preparar_labels_treino(y_int)

        val_mask = np.zeros(len(X), dtype=bool)
        if cfg['val_pct'] > 0 and np.all(g >= 0):
            k = max(2, int(round(100.0 / cfg['val_pct'])))
            val_mask = (g % k == 0)
            ok = (val_mask.any() and (~val_mask).any()
                  and len(np.unique(g[val_mask])) >= 2
                  and len(np.unique(y_int[val_mask])) >= 2
                  and len(np.unique(y_int[~val_mask])) >= 2)
            if not ok:
                val_mask[:] = False
        tem_val = bool(val_mask.any())
        Xt, yt = X[~val_mask], y[~val_mask]
        if tem_val:
            Xv, yv = X[val_mask], y[val_mask]

        desc_camadas = self._definir_camadas_treinaveis(cfg['camadas'])
        loss = getattr(self.model, 'loss', None)
        if not loss:
            loss = 'binary_crossentropy' if self.is_binary else 'sparse_categorical_crossentropy'
        self.model.compile(optimizer=Adam(cfg['lr']), loss=loss, metrics=['accuracy'])

        ep_max = cfg['epocas'] if not continuo else max(1, min(3, cfg['epocas']))
        melhor_w = self.model.get_weights()
        l0 = a0 = melhor_loss = None
        if tem_val:
            r0 = self.model.evaluate(Xv, yv, verbose=0)
            l0, a0 = float(r0[0]), float(r0[1])
            melhor_loss = l0

        ep_usadas, espera = 0, 0
        for _ in range(ep_max):
            self.model.fit(Xt, yt, epochs=1, batch_size=cfg['batch'], shuffle=True, verbose=0)
            ep_usadas += 1
            if tem_val:
                lv = float(self.model.evaluate(Xv, yv, verbose=0)[0])
                if lv < melhor_loss - 1e-4:
                    melhor_loss = lv
                    melhor_w = self.model.get_weights()
                    espera = 0
                else:
                    espera += 1
                    if espera >= cfg['paciencia']:
                        break

        msg = f"TL concluído: {len(Xt)} janelas de treino | {ep_usadas} épocas | LR {cfg['lr']:g} | {desc_camadas}"
        if tem_val:
            melhorou = melhor_loss < l0 - 1e-4
            self.model.set_weights(melhor_w)
            rf = self.model.evaluate(Xv, yv, verbose=0)
            n_trials_val = len(np.unique(g[val_mask]))
            msg += (f" | validação ({n_trials_val} trials, {len(Xv)} janelas): loss {l0:.3f}→{float(rf[0]):.3f}, "
                    f"acc {a0 * 100:.0f}%→{float(rf[1]) * 100:.0f}%")
            if not melhorou:
                msg += " | SEM MELHORA na validação: pesos originais mantidos"
        else:
            msg += " | sem validação (poucos trials)"
        return msg

    def _preparar_labels_treino(self, y_list):
        y_arr = np.array(y_list, dtype=np.int32)
        if self.is_binary:
            return y_arr.astype(np.float32)
        loss_name = str(getattr(self.model, 'loss', '')).lower()
        if "categorical" in loss_name and "sparse" not in loss_name and to_categorical is not None:
            return to_categorical(y_arr, num_classes=self.num_classes)
        return y_arr

    def run(self):
        while self.rodando:
            if not self.fila_treino.empty():
                self._ocupado_treinando = True
                X_acum, y_acum, g_acum, cont_acum = [], [], [], False
                while not self.fila_treino.empty():
                    try:
                        d, l, g_item, cont_item = self.fila_treino.get_nowait()
                        X_acum.extend(d)
                        y_acum.extend(l)
                        g_acum.extend(g_item if g_item is not None and len(g_item) == len(d) else [-1] * len(d))
                        cont_acum = cont_acum or cont_item
                    except queue.Empty:
                        break

                if len(X_acum) > 0:
                    try:
                        with self._lock_modelo:
                            msg_tl = self._treinar_tl(X_acum, y_acum, g_acum, cont_acum)
                        self._ocupado_treinando = False
                        print(f"[TL] {msg_tl}")
                        self.sinal_treino_concluido.emit(True, msg_tl)
                    except Exception as e:
                        self._ocupado_treinando = False
                        msg_erro = f"Erro no Transfer Learning: {e}"
                        print(f"❌ {msg_erro}")
                        self.sinal_treino_concluido.emit(False, msg_erro)
                else:
                    self._ocupado_treinando = False
                    self.sinal_treino_concluido.emit(False, "Sem dados válidos no lote de treino.")

            try:
                dados, is_training, label_real, is_test_only, tag = self.fila_predicao.get_nowait()
                self._relogio_predict.start()
                with self._lock_modelo:
                    res = self.model.predict(dados, verbose=0)[0]
                self.ultimo_tempo_predict_ms = self._relogio_predict.elapsed()

                if self.is_binary:
                    val = float(res[0])
                    pred = 0 if val < 0.5 else 1
                    prob = [1.0 - val, val]
                else:
                    pred = int(np.argmax(res))
                    prob = [float(x) for x in res.tolist()]

                self.sinal_predicao.emit(pred, prob, is_training, label_real, is_test_only, tag)
            except queue.Empty:
                sleep(0.008)
            except Exception as e:
                print(f"❌ ERRO IA Predict: {e}")

    def pedir_predicao(self, dados, is_training=False, label_real=None, is_test_only=False, tag=None):
        if self._ocupado_treinando:
            self.epocas_puladas += 1
            return
        while self.fila_predicao.qsize() >= 2:
            try:
                self.fila_predicao.get_nowait()
                self.epocas_puladas += 1
            except queue.Empty:
                break
        self.fila_predicao.put((dados, is_training, label_real, is_test_only, tag))

    def iniciar_transfer_learning(self, dados, labels, grupos=None, continuo=False):
        if len(dados) > 0 and len(dados) == len(labels):
            self.fila_treino.put((list(dados), list(labels), list(grupos) if grupos is not None else None, bool(continuo)))

    def aguardar_conclusao(self, timeout_s=5.0):
        t0 = time()
        while (self._ocupado_treinando or not self.fila_treino.empty()) and (time() - t0 < timeout_s):
            sleep(0.05)

    def predict_seguro(self, X_test):
        self.aguardar_conclusao()
        with self._lock_modelo:
            return self.model.predict(X_test, verbose=0)

    def salvar_modelo_seguro(self, caminho):
        self.aguardar_conclusao()
        with self._lock_modelo:
            self.model.save(caminho)

    def parar(self):
        self.rodando = False


