"""Real-time EEG signal acquisition over LSL, UDP, and TCP with FIFO ring buffers."""

from __future__ import annotations

import json
import socket
import xml.etree.ElementTree as ET

import numpy as np
from pylsl import StreamInlet, resolve_byprop
from scipy.fft import rfft

from config import ELECTRODE_SYNONYMS

# Backwards-compatible alias
SINONIMOS_ELETRODOS = ELECTRODE_SYNONYMS


class Aquisicao:
    """Multi-protocol EEG acquisition engine (LSL / UDP / TCP) with 16-to-64+ channel FIFO buffering."""

    def __init__(
        self,
        len_data: int,
        num_canais: int = 16,
        xlim_FFT: int = 2500,
        smooth_factor: float = 0,
        protocolo: str = "LSL",
        fs: float = 200.0,
    ):
        self.len_data = int(len_data)
        self.max_len = self.len_data
        self.num_canais = int(num_canais)
        self.raw_num_canais = max(self.num_canais, 16)
        self.fs = float(fs)
        self.fs_real = None
        self.srate_lsl_detectada = None
        self.conectado = False

        # Display FIFO buffer (num_canais) and full raw channel buffer (up to 64+ channels)
        self.current_data = np.zeros((self.len_data, self.num_canais))
        self.raw_data = np.zeros((self.len_data, self.raw_num_canais))
        self.new_len = 0
        self.amostras_validas = 0
        self.valid_samples = 0
        self.amostras_totais = 0
        self.ultimo_ch_chegados = 0

        self.protocolo = str(protocolo).split()[0].upper()

        # LSL state
        self.inlet = None
        self.streams = []

        # Raw network socket state (OpenBCI UDP/JSON & Curry TCP float32)
        self.ip_udp = "0.0.0.0"
        self.ip_tcp = "192.168.56.1"
        self.porta = 4455
        self.sock = None
        self._tcp_buffer = bytearray()
        self.buffer_daisy = []

        self.xlim_FFT = int(xlim_FFT)
        self.fft_len = self.len_data * 2
        self.fft_smooth_factor = smooth_factor
        self.fft_buffer_history = np.zeros((self.num_canais, self.xlim_FFT))
        self.fft_data = np.zeros((self.xlim_FFT, self.num_canais))
        self.channels: dict[str, int] = {}

    def _redimensionar_raw_data(self, novo_num_canais_brutos: int) -> None:
        if novo_num_canais_brutos <= self.raw_num_canais:
            return
        antigo = self.raw_data
        self.raw_data = np.zeros((self.len_data, novo_num_canais_brutos))
        self.raw_data[:, :antigo.shape[1]] = antigo
        self.raw_num_canais = novo_num_canais_brutos

    def conectar(self) -> None:
        self.valid_samples = 0
        self.amostras_validas = 0
        self._tcp_buffer.clear()

        if self.protocolo == "LSL":
            print("Aguardando stream EEG via LSL...")
            self.streams = resolve_byprop("type", "EEG", timeout=3)
            if self.streams:
                self.inlet = StreamInlet(self.streams[0])
                self.conectado = True

                info = self.inlet.info()
                srate = info.nominal_srate()
                if srate and srate > 0:
                    self.fs = float(srate)
                    self.fs_real = float(srate)
                    self.srate_lsl_detectada = float(srate)
                    print(f"[LSL] Nominal sampling rate detected: {self.fs_real} Hz")

                ch_count = info.channel_count()
                if ch_count > 0:
                    self._redimensionar_raw_data(ch_count)

                self.get_channel_labels()
                print("Connected to LSL stream successfully!")
            else:
                print("No EEG LSL stream found.")
                self.conectado = False

        elif self.protocolo == "UDP":
            print(f"Listening for UDP broadcast on port {self.porta}...")
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.sock.bind((self.ip_udp, self.porta))
                self.sock.setblocking(False)
                self.conectado = True
                print("UDP listener bound successfully!")
            except Exception as exc:
                print(f"Error opening UDP port: {exc}")
                self.conectado = False

        elif self.protocolo == "TCP":
            print(f"Connecting to TCP server ({self.ip_tcp}:{self.porta})...")
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(2.5)
                self.sock.connect((self.ip_tcp, self.porta))
                self.sock.setblocking(False)
                self.conectado = True
                print("Connected to TCP server successfully!")
            except Exception as exc:
                print(f"Error connecting to TCP server ({self.ip_tcp}:{self.porta}): {exc}")
                self.conectado = False

    def adquirir(self):
        """Pull new EEG samples from LSL/UDP/TCP and roll them into the FIFO ring buffers."""
        if not self.conectado:
            return None

        chunk = []
        if self.protocolo == "LSL":
            pulled_chunk, _ = self.inlet.pull_chunk(timeout=0.0)
            if pulled_chunk:
                chunk = pulled_chunk

        elif self.protocolo in ("UDP", "TCP"):
            try:
                while True:
                    if self.protocolo == "TCP":
                        data = self.sock.recv(65536)
                    else:
                        data, _ = self.sock.recvfrom(65536)
                    if not data:
                        break

                    dados_raw = []
                    try:
                        texto = data.decode("utf-8")
                        pacote = json.loads(texto)
                        if isinstance(pacote, dict):
                            for chave in ("data", "chunk", "eeg", "timeSeriesRaw", "samples"):
                                if chave in pacote:
                                    dados_raw = pacote[chave]
                                    break
                            if not dados_raw:
                                for val in pacote.values():
                                    if isinstance(val, list):
                                        dados_raw = val
                                        break
                        elif isinstance(pacote, list):
                            dados_raw = pacote
                    except Exception:
                        canais_esp = max(self.raw_num_canais, self.num_canais)
                        bytes_por_frame = canais_esp * 4
                        if self.protocolo == "TCP":
                            self._tcp_buffer.extend(data)
                            n_frames = len(self._tcp_buffer) // bytes_por_frame
                            if n_frames > 0:
                                n_bytes = n_frames * bytes_por_frame
                                raw_bytes = bytes(self._tcp_buffer[:n_bytes])
                                del self._tcp_buffer[:n_bytes]
                                arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(n_frames, canais_esp)
                                dados_raw = arr.tolist()
                        else:
                            n_floats = len(data) // 4
                            if n_floats >= canais_esp:
                                n_frames = n_floats // canais_esp
                                arr = np.frombuffer(
                                    data[: n_frames * bytes_por_frame], dtype=np.float32
                                ).reshape(n_frames, canais_esp)
                                dados_raw = arr.tolist()

                    if not dados_raw:
                        continue
                    if not isinstance(dados_raw[0], list):
                        dados_raw = [dados_raw]

                    for amostra in dados_raw:
                        amostra_formatada = list(amostra)
                        if self.num_canais == 16 and len(amostra_formatada) == 8:
                            if not self.buffer_daisy:
                                self.buffer_daisy = amostra_formatada
                                continue
                            amostra_formatada = self.buffer_daisy + amostra_formatada
                            self.buffer_daisy = []
                        chunk.append(amostra_formatada)
            except BlockingIOError:
                pass
            except Exception as exc:
                print(f"[NETWORK WARNING] {exc}")

        if not chunk:
            self.new_len = 0
            return None

        self.ultimo_ch_chegados = (
            max((len(a) for a in chunk), default=0) if isinstance(chunk[0], (list, tuple)) else 0
        )

        try:
            chunk_np = np.array(chunk, dtype=float)
            if chunk_np.ndim == 1:
                chunk_np = np.expand_dims(chunk_np, axis=0)
        except Exception:
            return None

        if len(chunk_np) > self.len_data:
            chunk_np = chunk_np[-self.len_data:]

        self.new_len = len(chunk_np)
        self.amostras_validas = min(self.len_data, self.amostras_validas + self.new_len)
        self.valid_samples = self.amostras_validas
        self.amostras_totais += self.new_len

        ch_chegados = chunk_np.shape[1]
        if ch_chegados > self.raw_num_canais:
            self._redimensionar_raw_data(ch_chegados)

        self.raw_data = np.roll(self.raw_data, -self.new_len, axis=0)
        self.raw_data[-self.new_len:, :ch_chegados] = chunk_np
        if ch_chegados < self.raw_num_canais:
            self.raw_data[-self.new_len:, ch_chegados:] = 0.0

        if ch_chegados < self.num_canais:
            pad_zeros = np.zeros((chunk_np.shape[0], self.num_canais - ch_chegados))
            chunk_vis = np.hstack((chunk_np, pad_zeros))
        elif ch_chegados > self.num_canais:
            chunk_vis = chunk_np[:, :self.num_canais]
        else:
            chunk_vis = chunk_np

        self.current_data = np.roll(self.current_data, -self.new_len, axis=0)
        self.current_data[-self.new_len:, :] = chunk_vis

        return chunk_vis.tolist()

    def alimentar_bloco_externo(self, novos_dados) -> None:
        """Feed external samples (offline playback or synthetic simulation) into the FIFO buffers."""
        chunk_np = np.array(novos_dados, dtype=float)
        if chunk_np.ndim == 1:
            chunk_np = np.expand_dims(chunk_np, axis=0)

        n_amostras, ch_chegados = chunk_np.shape
        if n_amostras == 0:
            return

        if n_amostras > self.len_data:
            chunk_np = chunk_np[-self.len_data:]
            n_amostras = self.len_data

        if ch_chegados > self.raw_num_canais:
            self._redimensionar_raw_data(ch_chegados)

        self.new_len = n_amostras
        self.amostras_validas = min(self.len_data, self.amostras_validas + n_amostras)
        self.valid_samples = self.amostras_validas
        self.amostras_totais += n_amostras

        self.raw_data = np.roll(self.raw_data, -n_amostras, axis=0)
        self.raw_data[-n_amostras:, :ch_chegados] = chunk_np

        if ch_chegados < self.num_canais:
            pad = np.zeros((n_amostras, self.num_canais - ch_chegados))
            chunk_vis = np.hstack((chunk_np, pad))
        else:
            chunk_vis = chunk_np[:, :self.num_canais]

        self.current_data = np.roll(self.current_data, -n_amostras, axis=0)
        self.current_data[-n_amostras:, :] = chunk_vis

    def predict(self, model):
        return model.predict(self.current_data[np.newaxis, :, :])

    def compute_fft(self, n_fft=None):
        fs_val = getattr(self, "fs", 200.0)
        segment = self.current_data[-self.xlim_FFT:, :]
        fft_vals = rfft(segment, axis=0)
        mag = np.abs(fft_vals)
        limite = min(mag.shape[0], self.fft_data.shape[0])
        self.fft_data[:limite, :] = mag[:limite, :]
        freqs = np.linspace(0, fs_val / 2.0, limite, endpoint=True)
        return freqs, self.fft_data[:limite, :]

    def resolver_indice_canal(self, nome_canal: str, idx_fallback=None):
        """Resolve an electrode index considering 10-20 <-> 10-10 synonyms (e.g., T3 <-> T7)."""
        if not self.channels:
            return idx_fallback
        canais_limpos = {str(k).strip().upper(): v for k, v in self.channels.items()}
        alvo = str(nome_canal).strip().upper()
        if alvo in canais_limpos:
            return canais_limpos[alvo]
        alt = SINONIMOS_ELETRODOS.get(alvo)
        if alt and alt in canais_limpos:
            return canais_limpos[alt]
        return None

    def validar_canais_ia(self, nomes_canais: list[str]) -> list[str]:
        """Return list of requested AI channels missing from the active channel map."""
        if not self.channels:
            return []
        faltantes = []
        for nome in nomes_canais:
            idx_real = self.resolver_indice_canal(nome, idx_fallback=None)
            if idx_real is None or idx_real >= self.raw_data.shape[1]:
                faltantes.append(nome)
        return faltantes

    def pegar_canais_especificos(self, nomes_canais: list[str]) -> np.ndarray:
        """Extract specific channels in order directly from the full raw buffer."""
        ch_solicitados = len(nomes_canais)
        fonte = self.raw_data if hasattr(self, "raw_data") else self.current_data
        tempo_total = fonte.shape[0]
        dados_out = np.zeros((tempo_total, ch_solicitados))

        if not self.channels:
            limite = min(ch_solicitados, fonte.shape[1])
            dados_out[:, :limite] = fonte[:, :limite]
            return dados_out

        canais_limpos = {str(k).strip().upper(): v for k, v in self.channels.items()}
        for idx_ordem, nome in enumerate(nomes_canais):
            nome_up = str(nome).strip().upper()
            alt_up = SINONIMOS_ELETRODOS.get(nome_up, nome_up)
            idx_real = canais_limpos.get(nome_up, canais_limpos.get(alt_up, None))
            if idx_real is not None and 0 <= idx_real < fonte.shape[1]:
                dados_out[:, idx_ordem] = fonte[:, idx_real]
        return dados_out

    def get_channel_labels(self) -> dict[str, int]:
        """Parse channel labels and sampling rate from LSL stream XML metadata."""
        if self.protocolo == "LSL" and self.conectado and self.inlet is not None:
            try:
                info = self.inlet.info()
                if info.nominal_srate() > 0:
                    self.srate_lsl_detectada = float(info.nominal_srate())
                    self.fs = self.srate_lsl_detectada
                    self.fs_real = self.srate_lsl_detectada

                ch_count = info.channel_count()
                if ch_count > 0:
                    self._redimensionar_raw_data(ch_count)

                channels_node = info.desc().child("channels")
                ch_node = channels_node.child("channel")
                channel_labels: dict[str, int] = {}
                canais_vistos: set[str] = set()

                for i in range(ch_count):
                    if ch_node.empty():
                        break
                    label_str = ch_node.child_value("label") or ch_node.child_value("name")
                    label_limpo = str(label_str).strip()
                    label_up = label_limpo.upper()
                    if label_up and label_up != "NONE" and label_up not in canais_vistos:
                        canais_vistos.add(label_up)
                        channel_labels[label_limpo] = i
                    ch_node = ch_node.next_sibling("channel")

                # ElementTree fallback for non-standard LSL XML layouts
                if not channel_labels:
                    xml_completo = info.as_xml()
                    if xml_completo:
                        root = ET.fromstring(xml_completo)
                        for i, ch_elem in enumerate(root.findall(".//channel")):
                            lbl = (
                                ch_elem.findtext("label")
                                or ch_elem.findtext("name")
                                or ch_elem.get("label")
                            )
                            if lbl:
                                lbl_up = lbl.strip().upper()
                                if lbl_up and lbl_up != "NONE" and lbl_up not in canais_vistos:
                                    canais_vistos.add(lbl_up)
                                    channel_labels[lbl.strip()] = i

                if channel_labels:
                    self.channels = channel_labels
                    self._redimensionar_raw_data(
                        max(self.raw_num_canais, max(channel_labels.values()) + 1)
                    )
                    print(f"[LSL XML] {len(self.channels)} channels mapped: {list(self.channels.keys())}")
                else:
                    print("[LSL XML] Stream did not expose channel names in XML metadata.")
            except Exception as exc:
                print(f"[LSL XML ERROR] {exc}")
        return self.channels

    def channel_labels_by_file(self, file_path: str) -> dict[str, int]:
        """Load channel index mapping from a text file (format: '<1-based idx> - <label>')."""
        channel_labels: dict[str, int] = {}
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or "-" not in line:
                        continue
                    idx_part, label_str = line.split("-", 1)
                    idx_real = int(idx_part.strip()) - 1
                    if idx_real >= 0 and label_str.strip():
                        channel_labels[label_str.strip()] = idx_real
            if channel_labels:
                self.channels = channel_labels
                self._redimensionar_raw_data(
                    max(self.raw_num_canais, max(channel_labels.values()) + 1)
                )
        except Exception as exc:
            print(f"[CHANNEL FILE ERROR] Failed reading '{file_path}': {exc}")
        return channel_labels
