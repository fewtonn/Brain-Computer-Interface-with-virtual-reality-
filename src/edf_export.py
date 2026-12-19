# -*- coding: utf-8 -*-
"""
exportacao_edf.py
-----------------
Utilitários de exportação para o programa de BCI de imagética motora:

  * sanitizar_marcacoes(): remove duplicatas, marcações inválidas e trials
    sobrepostos antes de gravar o _marcacoes.txt.
  * salvar_edf_mais():      grava um EDF+ (EEG contínuo + anotações) legível
    no EEGLAB (File > Import data > Using EEGLAB functions and plugins >
    From EDF/EDF+/GDF files (BIOSIG plugin)) e em outros visualizadores.

Não depende de mne / pyedflib: o escritor EDF+ é feito só com numpy.
"""
import os
import unicodedata
from datetime import datetime

import numpy as np

_MESES = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
          "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# ---------------------------------------------------------------------------
# 1) LIMPEZA DAS MARCAÇÕES
# ---------------------------------------------------------------------------
def sanitizar_marcacoes(marcacoes, n_amostras=None):
    """
    Recebe a lista [[start, end, classe_predita, classe_real], ...] e devolve
    uma lista limpa, na mesma ordem:
      - descarta linhas malformadas e com end <= start;
      - limita end ao tamanho do sinal (n_amostras), se informado;
      - remove linhas idênticas (duplicatas exatas);
      - remove marcação do mesmo tipo (trial ou baseline) que comece antes do
        fim da anterior do mesmo tipo (sobreposição = fechamento espúrio).
    """
    limpas = []
    vistos = set()
    ultimo_fim = {True: -1, False: -1}   # True = baseline (99), False = trial

    for m in marcacoes:
        try:
            ini, fim, pred, real = (int(m[0]), int(m[1]), int(m[2]), int(m[3]))
        except (TypeError, ValueError, IndexError):
            continue
        if n_amostras is not None:
            fim = min(fim, int(n_amostras))
        if ini < 0 or fim <= ini:
            continue
        chave = (ini, fim, pred, real)
        if chave in vistos:
            continue
        eh_base = (real == 99)
        if ini < ultimo_fim[eh_base]:
            continue
        vistos.add(chave)
        ultimo_fim[eh_base] = fim
        limpas.append([ini, fim, pred, real])
    return limpas


# ---------------------------------------------------------------------------
# 2) ESCRITOR EDF+
# ---------------------------------------------------------------------------
def _ascii(txt):
    """Texto ASCII sem acentos, sem espaços e sem caracteres de controle EDF."""
    txt = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode("ascii")
    for ch in ("\x14", "\x15", "\x00"):
        txt = txt.replace(ch, "")
    return txt.strip().replace(" ", "_")


def _campo(txt, n):
    """Campo ASCII de largura fixa n (preenchido com espaços)."""
    return str(txt).encode("ascii", "replace")[:n].ljust(n)


def _num8(v):
    """Número formatado em no máximo 8 caracteres (exigência do cabeçalho EDF)."""
    for casas in (3, 2, 1, 0):
        s = f"{v:.{casas}f}"
        if len(s) <= 8:
            return s
    return f"{v:.0f}"[:8]


def _nome_classe(nomes, idx):
    if idx == 99:
        return "Baseline"
    if nomes is not None and 0 <= idx < len(nomes):
        return _ascii(nomes[idx])
    return f"Classe{idx}"


def _montar_eventos(marcacoes, fs, nomes_classes, t_repouso_s, n_amostras):
    """
    Converte as marcações em eventos pontuais (onset_s, duracao_s, texto):

      Acao_<classe_real>_Inicio / Acao_<classe_real>_Fim   (só a classe REAL)
      Repouso_Inicio / Repouso_Fim

    Cada marcação de trial já cobre exatamente a ação (start..end); cada
    baseline cobre exatamente o repouso. Se a sessão não gravou baselines,
    o repouso é derivado do fim de cada ação (fim + t_repouso, limitado ao
    fim do sinal).
    """
    eventos = []
    tem_baseline = any(m[3] == 99 for m in marcacoes)
    pts_rep = int(round(t_repouso_s * fs))
    for ini, fim, _pred, real in marcacoes:
        if real == 99:
            eventos.append((ini / fs, 0.0, "Repouso_Inicio"))
            eventos.append((fim / fs, 0.0, "Repouso_Fim"))
        else:
            nome = "Acao_" + _nome_classe(nomes_classes, real)
            eventos.append((ini / fs, 0.0, nome + "_Inicio"))
            eventos.append((fim / fs, 0.0, nome + "_Fim"))
            if not tem_baseline and pts_rep > 0:
                fim_rep = min(fim + pts_rep, n_amostras)
                if fim_rep > fim:
                    eventos.append((fim / fs, 0.0, "Repouso_Inicio"))
                    eventos.append((fim_rep / fs, 0.0, "Repouso_Fim"))
    eventos.sort(key=lambda e: e[0])
    return eventos


def salvar_edf_mais(caminho, dados, canais, fs, marcacoes=None,
                    nomes_classes=None, t_repouso_s=2.5, inicio=None,
                    paciente_id="X", t_acao_s=None):
    """
    Grava um EDF+ contínuo.

    caminho       : arquivo .edf de saída
    dados         : array (n_amostras, n_canais) em microvolts
    canais        : lista de nomes dos canais
    fs            : taxa de amostragem (Hz), inteira (ex.: 200)
    marcacoes     : lista [[start, end, pred, real], ...] (use sanitizar_marcacoes)
    nomes_classes : lista com os nomes das classes (índice = classe)
    t_repouso_s   : duração do repouso em segundos (só usada se não houver baselines)
    t_acao_s      : (obsoleto, ignorado — a ação vem das marcações)
    inicio        : datetime do início da gravação (padrão: agora)

    Observações:
      * Registros de 1 s; se o número de amostras não for múltiplo de fs, o
        último registro é completado repetindo a última amostra e um evento
        'Fim_dos_dados' marca onde o sinal real termina.
      * Resolução: int16 com faixa por canal (~0,01 uV para sinais de ±300 uV).
    """
    dados = np.asarray(dados, dtype=np.float64)
    if dados.ndim != 2 or dados.shape[0] == 0:
        raise ValueError("dados deve ser uma matriz (n_amostras, n_canais) não vazia")
    n, n_ch = dados.shape
    canais = list(canais)[:n_ch]
    if len(canais) < n_ch:
        canais += [f"CH{i + 1}" for i in range(len(canais), n_ch)]

    fs_int = int(round(fs))
    if fs_int < 1:
        raise ValueError("fs inválido")
    dur_rec = 1.0                      # segundos por registro
    spr = fs_int                       # amostras por registro (por canal)
    n_rec = int(np.ceil(n / spr))
    n_pad = n_rec * spr - n
    if n_pad:
        dados = np.vstack([dados, np.repeat(dados[-1:], n_pad, axis=0)])

    # --- escala por canal --------------------------------------------------
    dig_min, dig_max = -32768, 32767
    phys_max_s, phys_min_s, gains, digs = [], [], [], []
    for c in range(n_ch):
        m = float(np.max(np.abs(dados[:, c])))
        m = max(1.0, np.ceil(m * 1.01 * 1000.0) / 1000.0)
        pmax_s, pmin_s = _num8(m), _num8(-m)
        pmax, pmin = float(pmax_s), float(pmin_s)
        gain = (pmax - pmin) / float(dig_max - dig_min)
        d = np.rint((dados[:, c] - pmin) / gain) + dig_min
        digs.append(np.clip(d, dig_min, dig_max).astype("<i2"))
        phys_max_s.append(pmax_s)
        phys_min_s.append(pmin_s)
        gains.append(gain)
    digs = np.stack(digs, axis=1)      # (n_total, n_ch)

    # --- anotações ----------------------------------------------------------
    eventos = _montar_eventos(marcacoes or [], fs_int, nomes_classes, t_repouso_s, n)
    if n_pad:
        eventos.append((n / fs_int, 0.0, "Fim_dos_dados"))
        eventos.sort(key=lambda e: e[0])

    tal_por_rec = [[] for _ in range(n_rec)]
    for onset, dur, texto in eventos:
        r = min(max(int(onset // dur_rec), 0), n_rec - 1)
        txt = _ascii(texto).encode("ascii")
        if dur and dur > 0:
            tal = f"+{onset:.3f}".encode() + b"\x15" + f"{dur:.3f}".encode() + b"\x14" + txt + b"\x14\x00"
        else:
            tal = f"+{onset:.3f}".encode() + b"\x14" + txt + b"\x14\x00"
        tal_por_rec[r].append(tal)

    blocos_ann = []
    for r in range(n_rec):
        tempo = f"+{r * dur_rec:g}".encode() + b"\x14\x14\x00"   # TAL de tempo (obrigatório)
        blocos_ann.append(tempo + b"".join(tal_por_rec[r]))
    n_ann = int(np.ceil(max(len(b) for b in blocos_ann) / 2.0))
    n_ann = max(n_ann, 30)
    blocos_ann = [b.ljust(n_ann * 2, b"\x00") for b in blocos_ann]

    # --- cabeçalho ----------------------------------------------------------
    inicio = inicio or datetime.now()
    ns = n_ch + 1
    dt = inicio
    startdate_rec = f"{dt.day:02d}-{_MESES[dt.month - 1]}-{dt.year}"

    cab = b""
    cab += _campo("0", 8)
    cab += _campo(f"{_ascii(paciente_id) or 'X'} X X X", 80)
    cab += _campo(f"Startdate {startdate_rec} X X X", 80)
    cab += _campo(dt.strftime("%d.%m.%y"), 8)
    cab += _campo(dt.strftime("%H.%M.%S"), 8)
    cab += _campo(str(256 * (ns + 1)), 8)
    cab += _campo("EDF+C", 44)
    cab += _campo(str(n_rec), 8)
    cab += _campo(f"{dur_rec:g}", 8)
    cab += _campo(str(ns), 4)

    def por_sinal(valores_eeg, valor_ann, largura):
        return b"".join(_campo(v, largura) for v in valores_eeg) + _campo(valor_ann, largura)

    cab += por_sinal([_ascii(c)[:16] for c in canais], "EDF Annotations", 16)
    cab += por_sinal(["AgAgCl electrode"] * n_ch, "", 80)
    cab += por_sinal(["uV"] * n_ch, "", 8)
    cab += por_sinal(phys_min_s, "-1", 8)
    cab += por_sinal(phys_max_s, "1", 8)
    cab += por_sinal([str(dig_min)] * n_ch, str(dig_min), 8)
    cab += por_sinal([str(dig_max)] * n_ch, str(dig_max), 8)
    cab += por_sinal([""] * n_ch, "", 80)
    cab += por_sinal([str(spr)] * n_ch, str(n_ann), 8)
    cab += por_sinal([""] * n_ch, "", 32)
    assert len(cab) == 256 * (ns + 1), "cabeçalho EDF com tamanho inesperado"

    # --- registros ----------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    with open(caminho, "wb") as f:
        f.write(cab)
        for r in range(n_rec):
            fatia = digs[r * spr:(r + 1) * spr, :]          # (spr, n_ch)
            f.write(np.ascontiguousarray(fatia.T).tobytes())  # canal a canal
            f.write(blocos_ann[r])
    return caminho
