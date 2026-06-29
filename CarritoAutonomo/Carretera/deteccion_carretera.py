"""
deteccion_carretera.py
======================
Deteccion robusta de la carretera/pista para un carrito autonomo.

Pensado para PISTA IMPRESA / CIRCUITO A ESCALA (iluminacion controlada),
pero se comporta de forma honesta ante video de carretera real: si lo que
ve no parece una banda de carril coherente, baja la confianza en vez de
inventar una decision.

Estrategia
----------
  1. ROI inferior: el plano del suelo frente al carrito.
  2. Calibracion de color MULTI-PARCHE: se muestrea una rejilla de parches
     en la franja inferior-central y se toma el consenso (mediana de los
     parches mas "carretera-like", de menor saturacion). Asi un parche que
     caiga sobre una linea/meta/sombra no contamina la referencia.
  3. Mascara por color en espacio Lab + bandas adaptativas de S/V.
  4. SEGUIMIENTO DE BANDA de abajo hacia arriba con continuidad geometrica:
     la carretera NO puede ensancharse al alejarse (perspectiva), de modo
     que el fondo brillante (pasto, muros, cielo) -que si se ensancha- se
     rechaza de forma natural.
  5. Ajuste polinomial de la linea central -> error lateral + curvatura.
  6. Confianza HONESTA: penaliza mascaras inverosimiles (desbordadas,
     discontinuas, con mal ajuste) en lugar de premiar segmentos anchos.
  7. Suavizado temporal (EMA) + manejo de "carril perdido".

El modulo no abre ventanas ni camaras: solo procesa frames. Los runners
(carretera.py para imagen, carreteraEnVivo.py para video/camara) lo usan.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np


# ===================== CONFIGURACION =====================
@dataclass
class Config:
    # ---- ROI ----
    roi_ini: float = 0.45            # fraccion de la imagen donde empieza la ROI inferior

    # ---- filas de muestreo dentro de la ROI (de arriba=lejos a abajo=cerca) ----
    n_filas: int = 9
    fila_min: float = 0.10
    fila_max: float = 0.94

    # ---- calibracion de color (rejilla de parches) ----
    cal_y0: float = 0.58             # franja vertical donde muestrear (relativa a la ROI)
    cal_y1: float = 0.97
    cal_x0: float = 0.25             # franja horizontal (relativa a la ROI)
    cal_x1: float = 0.75
    cal_cols: int = 4
    cal_filas: int = 3
    cal_frac_consenso: float = 0.6   # fraccion de parches (los de menor saturacion) que forman el consenso

    # ---- umbrales de la mascara de color ----
    lab_thr: float = 42.0            # distancia maxima en Lab a la referencia
    sat_margen: float = 35.0         # margen de saturacion sobre la referencia
    sat_min_cap: int = 60
    sat_max_cap: int = 120
    val_margen: float = 70.0         # +/- margen de valor (brillo)

    # ---- extraccion de runs por fila ----
    max_gap_div: int = 320           # huecos <= wr/max_gap_div se unen dentro de un run
    min_len_div: int = 45            # longitud minima de run = wr/min_len_div

    # ---- seguimiento de banda (continuidad) ----
    peso_centro: float = 1.0         # penaliza saltos del centro entre filas
    peso_ensanche: float = 0.6       # penaliza que el carril se ensanche al alejarse
    tol_ensanche: float = 0.18       # tolerancia antes de penalizar ensanche
    peso_ancho: float = 0.03         # leve preferencia a runs con cuerpo (anti-ruido)
    max_w_frac: float = 0.80         # un run mas ancho que esto se trata como desborde
    pena_flood: float = 5000.0       # penalizacion (no infinita) por desborde
    max_filas_perdidas: int = 2      # filas seguidas sin continuacion antes de cortar la banda

    # ---- decision ----
    th_suave_ratio: float = 0.015
    th_fuerte_ratio: float = 0.035
    peso_err: float = 0.35           # error lateral actual
    peso_curva: float = 0.65         # tendencia/curvatura hacia adelante

    # ---- confianza minima para emitir una decision de giro ----
    conf_min: float = 0.45
    residual_max: float = 0.10       # residual del ajuste (fraccion de wr) que ya se considera malo

    # ---- suavizado temporal (EMA). 0 = sin memoria, 1 = solo lo nuevo ----
    alpha_color: float = 0.18
    alpha_centro: float = 0.35
    alpha_score: float = 0.25
    frames_perdido: int = 8          # frames con baja confianza antes de declarar "buscando carril"


@dataclass
class EstadoDetector:
    """Estado temporal entre frames (calibracion y suavizado)."""
    ref_lab: Optional[np.ndarray] = None
    sat_ref: Optional[float] = None
    val_ref: Optional[float] = None
    cx_near: Optional[float] = None
    cx_far: Optional[float] = None
    score: Optional[float] = None
    perdido: int = 0

    def reset(self):
        self.ref_lab = None
        self.sat_ref = None
        self.val_ref = None
        self.cx_near = None
        self.cx_far = None
        self.score = None
        self.perdido = 0


# ===================== UTILIDADES =====================
def _impar(n) -> int:
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def _ema(previo, nuevo, alpha):
    if previo is None:
        return float(nuevo)
    return (1.0 - alpha) * previo + alpha * float(nuevo)


def _ema_vec(previo, nuevo, alpha):
    nuevo = np.asarray(nuevo, dtype=np.float32)
    if previo is None:
        return nuevo
    return ((1.0 - alpha) * previo + alpha * nuevo).astype(np.float32)


def resize_por_ancho(img, ancho_objetivo):
    """Reduce la imagen si es mas ancha que ancho_objetivo (acelera el proceso)."""
    if ancho_objetivo <= 0 or img.shape[1] <= ancho_objetivo:
        return img
    escala = ancho_objetivo / float(img.shape[1])
    alto = int(round(img.shape[0] * escala))
    return cv2.resize(img, (ancho_objetivo, alto), interpolation=cv2.INTER_AREA)


def _limpiar(mask):
    base = max(3, min(mask.shape[:2]) // 90)
    k1 = np.ones((_impar(base), _impar(base)), np.uint8)
    k2 = np.ones((_impar(base * 2.2), _impar(base * 2.2)), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2)
    return mask


def _rellenar_huecos(mask):
    """Rellena huecos internos (lineas, marcas) del mayor contorno sin alterar el borde."""
    out = np.zeros_like(mask)
    conts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not conts:
        return out
    cv2.drawContours(out, [max(conts, key=cv2.contourArea)], -1, 255, -1)
    return out


# ===================== CALIBRACION DE COLOR =====================
def _calibrar(roi, estado, cfg):
    """Estima la referencia de color de la carretera por consenso multi-parche."""
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
    hsv = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_blur, cv2.COLOR_BGR2LAB)

    h, w = roi.shape[:2]
    ys = np.linspace(cfg.cal_y0, cfg.cal_y1, cfg.cal_filas + 1)
    xs = np.linspace(cfg.cal_x0, cfg.cal_x1, cfg.cal_cols + 1)

    parches = []  # cada uno: (sat_med, val_med, lab_med)
    for i in range(cfg.cal_filas):
        for j in range(cfg.cal_cols):
            y0, y1 = int(h * ys[i]), int(h * ys[i + 1])
            x0, x1 = int(w * xs[j]), int(w * xs[j + 1])
            if y1 - y0 < 2 or x1 - x0 < 2:
                continue
            ph = hsv[y0:y1, x0:x1].reshape(-1, 3)
            pl = lab[y0:y1, x0:x1].reshape(-1, 3)
            parches.append((
                float(np.median(ph[:, 1])),
                float(np.median(ph[:, 2])),
                np.median(pl, axis=0).astype(np.float32),
            ))

    if not parches:
        return hsv, lab  # sin datos: deja la referencia previa

    # Consenso: la carretera de una pista impresa es gris -> baja saturacion.
    # Tomamos los parches de MENOR saturacion (los mas "carretera-like") y,
    # de entre ellos, descartamos valores extremos de brillo.
    parches.sort(key=lambda p: p[0])
    k = max(1, int(round(len(parches) * cfg.cal_frac_consenso)))
    consenso = parches[:k]
    vals = np.array([p[1] for p in consenso])
    v_med = float(np.median(vals))
    # quita parches con brillo muy alejado de la mediana (sombras/brillos)
    consenso = [p for p in consenso if abs(p[1] - v_med) <= 60] or consenso

    ref_lab_nuevo = np.median(np.stack([p[2] for p in consenso]), axis=0).astype(np.float32)
    sat_ref_nuevo = float(np.median([p[0] for p in consenso]))
    val_ref_nuevo = float(np.median([p[1] for p in consenso]))

    estado.ref_lab = _ema_vec(estado.ref_lab, ref_lab_nuevo, cfg.alpha_color)
    estado.sat_ref = _ema(estado.sat_ref, sat_ref_nuevo, cfg.alpha_color)
    estado.val_ref = _ema(estado.val_ref, val_ref_nuevo, cfg.alpha_color)
    return hsv, lab


def _mascara_carretera(roi, estado, cfg):
    hsv, lab = _calibrar(roi, estado, cfg)

    sat_max = int(np.clip(estado.sat_ref + cfg.sat_margen, cfg.sat_min_cap, cfg.sat_max_cap))
    val_min = int(np.clip(estado.val_ref - cfg.val_margen, 20, 170))
    val_max = int(np.clip(estado.val_ref + cfg.val_margen, 90, 235))
    dist_lab = np.linalg.norm(lab.astype(np.float32) - estado.ref_lab, axis=2)

    mask = (
        (dist_lab < cfg.lab_thr) &
        (hsv[:, :, 1] <= sat_max) &
        (hsv[:, :, 2] >= val_min) &
        (hsv[:, :, 2] <= val_max)
    ).astype(np.uint8) * 255

    mask = _limpiar(mask)
    mask = _rellenar_huecos(mask)
    mask = _limpiar(mask)
    return mask


# ===================== EXTRACCION DE BANDA =====================
def _runs_en_fila(fila, max_gap, min_len):
    """Devuelve los segmentos (x1, x2) de pixeles encendidos uniendo huecos pequenos."""
    xs = np.where(fila > 0)[0]
    if len(xs) == 0:
        return []
    cortes = np.where(np.diff(xs) > max_gap)[0]
    inicio = 0
    runs = []
    for corte in np.append(cortes, len(xs) - 1):
        a = int(xs[inicio])
        b = int(xs[corte])
        if (b - a) >= min_len:
            runs.append((a, b))
        inicio = corte + 1
    return runs


def _elegir_run(runs, x_ref, w_ref, wr, cfg):
    """Elige el run que mejor continua la banda (cercania + sin ensanche al alejarse)."""
    mejor = None
    mejor_score = None
    for (x1, x2) in runs:
        cx = 0.5 * (x1 + x2)
        w = x2 - x1
        dentro = x1 <= x_ref <= x2
        d = 0.0 if dentro else abs(cx - x_ref)
        score = cfg.peso_centro * d
        # prior de perspectiva: al alejarse (fila mas arriba) NO debe ensancharse
        if w_ref is not None:
            umbral = w_ref * (1.0 + cfg.tol_ensanche)
            if w > umbral:
                score += cfg.peso_ensanche * (w - umbral)
        score -= cfg.peso_ancho * w           # leve cuerpo (anti-ruido), no domina
        if w > cfg.max_w_frac * wr:            # desborde casi seguro
            score += cfg.pena_flood
        if mejor_score is None or score < mejor_score:
            mejor = (x1, x2)
            mejor_score = score
    return mejor


def _seguir_banda(mask, filas_y, x_seed, cfg):
    """Sigue la carretera fila por fila desde ABAJO hacia ARRIBA.

    filas_y debe venir ordenada de mayor y (abajo/cerca) a menor y (arriba/lejos).
    Devuelve una lista de muestras [{y, x1, x2, cx, w}].
    """
    hr, wr = mask.shape
    max_gap = max(3, wr // cfg.max_gap_div)
    min_len = max(20, wr // cfg.min_len_div)

    muestras = []
    x_ref = x_seed
    w_ref = None
    perdidas = 0

    for y in filas_y:
        runs = _runs_en_fila(mask[y, :], max_gap, min_len)
        elegido = _elegir_run(runs, x_ref, w_ref, wr, cfg) if runs else None
        if elegido is None:
            perdidas += 1
            if perdidas > cfg.max_filas_perdidas:
                break
            continue
        x1, x2 = elegido
        cx = (x1 + x2) // 2
        muestras.append({"y": int(y), "x1": int(x1), "x2": int(x2),
                         "cx": int(cx), "w": int(x2 - x1)})
        x_ref = cx
        w_ref = x2 - x1
        perdidas = 0
    return muestras


# ===================== DECISION + CONFIANZA =====================
def _ajustar_linea(muestras):
    """Ajusta x = f(y) (polinomio grado 2 si hay suficientes puntos) y devuelve
    (cx_near, cx_far, residual_relativo) en coordenadas de la ROI."""
    ys = np.array([m["y"] for m in muestras], dtype=np.float64)
    xs = np.array([m["cx"] for m in muestras], dtype=np.float64)
    grado = 2 if len(muestras) >= 4 else 1
    coef = np.polyfit(ys, xs, grado)
    poly = np.poly1d(coef)
    y_near = float(ys.max())   # fila mas baja = mas cerca del carrito
    y_far = float(ys.min())    # fila mas alta = mas lejos
    cx_near = float(poly(y_near))
    cx_far = float(poly(y_far))
    residual = float(np.std(xs - poly(ys)))
    return cx_near, cx_far, residual, poly, (y_far, y_near)


def _confianza(muestras, n_filas, residual, wr, cfg):
    """Confianza HONESTA en [0,1] basada en geometria, no en lo ancho del segmento."""
    cobertura = len(muestras) / float(n_filas)

    anchos = np.array([m["w"] for m in muestras], dtype=np.float32)
    # forma: el carril debe tener ancho razonable y NO crecer al alejarse.
    # 'muestras' viene de abajo->arriba, asi que penalizamos cada ensanche hacia arriba.
    crecimientos = np.maximum(0.0, np.diff(anchos))          # ensanche al alejarse
    score_forma = 1.0 - min(1.0, float(crecimientos.sum()) / (wr * 0.5))
    # tambien penaliza anchos absurdos (desborde) o casi nulos
    frac_w = anchos / float(wr)
    plausible = np.mean((frac_w > 0.04) & (frac_w < cfg.max_w_frac))
    score_forma = 0.5 * score_forma + 0.5 * float(plausible)

    score_ajuste = 1.0 - min(1.0, residual / (wr * cfg.residual_max))

    conf = 0.5 * cobertura + 0.25 * score_forma + 0.25 * score_ajuste
    return float(np.clip(conf, 0.0, 1.0))


def _decidir(score, th_suave, th_fuerte):
    if score <= -th_fuerte:
        return "gira izquierda"
    if score < -th_suave:
        return "izquierda suave"
    if score >= th_fuerte:
        return "gira derecha"
    if score > th_suave:
        return "derecha suave"
    return "sigue recto"


# ===================== API PRINCIPAL =====================
def detectar(frame, estado: EstadoDetector, cfg: Config = None, dibujar: bool = True):
    """Procesa un frame BGR. Devuelve (overlay, mask_roi, info)."""
    if cfg is None:
        cfg = Config()

    h, w = frame.shape[:2]
    y0 = int(h * cfg.roi_ini)
    roi = frame[y0:, :].copy()
    mask = _mascara_carretera(roi, estado, cfg)

    hr, wr = mask.shape
    cx_img = wr // 2
    th_suave = max(18, int(wr * cfg.th_suave_ratio))
    th_fuerte = max(45, int(wr * cfg.th_fuerte_ratio))

    # filas de muestreo, ordenadas de ABAJO (cerca) hacia ARRIBA (lejos)
    filas = sorted({int(hr * r) for r in np.linspace(cfg.fila_min, cfg.fila_max, cfg.n_filas)},
                   reverse=True)
    x_seed = estado.cx_near if estado.cx_near is not None else cx_img
    muestras = _seguir_banda(mask, filas, x_seed, cfg)

    info = {
        "decision": "no detectado",
        "error": None,
        "curva": None,
        "score": None,
        "confianza": 0.0,
        "muestras": len(muestras),
        "n_filas": len(filas),
        "y0": y0,
    }

    vis = roi if dibujar else None
    poly = None
    rango_y = None

    if len(muestras) >= 3:
        cx_near_raw, cx_far_raw, residual, poly, rango_y = _ajustar_linea(muestras)
        confianza = _confianza(muestras, len(filas), residual, wr, cfg)

        estado.cx_near = _ema(estado.cx_near, cx_near_raw, cfg.alpha_centro)
        estado.cx_far = _ema(estado.cx_far, cx_far_raw, cfg.alpha_centro)

        err = estado.cx_near - cx_img
        curva = estado.cx_far - estado.cx_near
        score_raw = cfg.peso_err * err + cfg.peso_curva * curva
        estado.score = _ema(estado.score, score_raw, cfg.alpha_score)

        info["error"] = err
        info["curva"] = curva
        info["score"] = estado.score
        info["confianza"] = confianza

        if confianza >= cfg.conf_min:
            estado.perdido = 0
            info["decision"] = _decidir(estado.score, th_suave, th_fuerte)
        else:
            estado.perdido += 1
            info["decision"] = "buscando carril" if estado.perdido >= cfg.frames_perdido else "incierto"
    else:
        estado.perdido += 1
        if estado.perdido >= cfg.frames_perdido:
            estado.reset()  # carril perdido demasiado tiempo: recalibrar de cero

    if dibujar:
        _dibujar(vis, mask, muestras, poly, rango_y, estado, info, cx_img, hr, th_suave, th_fuerte)
        out = frame.copy()
        out[y0:, :] = vis
        cv2.line(out, (0, y0), (w, y0), (80, 80, 80), 1)
        _texto(out, info, len(filas))
    else:
        out = frame

    return out, mask, info


# ===================== VISUALIZACION =====================
def _dibujar(vis, mask, muestras, poly, rango_y, estado, info, cx_img, hr, th_suave, th_fuerte):
    # centro de imagen (rojo) por cada fila muestreada
    for m in muestras:
        cv2.circle(vis, (cx_img, m["y"]), 4, (0, 0, 255), -1)
        cv2.line(vis, (m["x1"], m["y"]), (m["x2"], m["y"]), (255, 0, 0), 2)
        cv2.circle(vis, (m["cx"], m["y"]), 4, (0, 255, 0), -1)

    # linea central ajustada (amarillo)
    if poly is not None and rango_y is not None:
        y_far, y_near = rango_y
        ys = np.linspace(y_far, y_near, 30)
        pts = np.array([[int(poly(y)), int(y)] for y in ys], dtype=np.int32)
        cv2.polylines(vis, [pts], False, (0, 255, 255), 2)

    if estado.cx_near is not None:
        cv2.line(vis, (int(estado.cx_near), 0), (int(estado.cx_near), hr - 1), (0, 255, 255), 2)
    if estado.cx_far is not None:
        cv2.line(vis, (int(estado.cx_far), 0), (int(estado.cx_far), hr - 1), (0, 180, 255), 1)

    # flecha de decision
    y_f = hr - 28
    dec = info["decision"]
    if "izquierda" in dec:
        cv2.arrowedLine(vis, (cx_img, y_f), (cx_img - 70, y_f), (0, 255, 255), 4, tipLength=0.25)
    elif "derecha" in dec:
        cv2.arrowedLine(vis, (cx_img, y_f), (cx_img + 70, y_f), (0, 255, 255), 4, tipLength=0.25)
    elif dec == "sigue recto":
        cv2.arrowedLine(vis, (cx_img, y_f), (cx_img, y_f - 55), (0, 255, 255), 4, tipLength=0.25)


def _texto(out, info, n_filas):
    F = cv2.FONT_HERSHEY_SIMPLEX
    conf = info["confianza"]
    color = (0, 255, 0) if conf >= 0.6 else (0, 200, 255) if conf >= 0.45 else (0, 0, 255)
    cv2.putText(out, f"decision: {info['decision']}", (18, 34), F, 0.8, (0, 255, 255), 2)
    cv2.putText(out, f"muestras: {info['muestras']}/{info['n_filas']}", (18, 64), F, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"confianza: {conf:.2f}", (18, 94), F, 0.7, color, 2)
    if info["error"] is not None:
        cv2.putText(out, f"error: {int(info['error'])}", (18, 124), F, 0.7, (255, 255, 255), 2)
    if info["curva"] is not None:
        cv2.putText(out, f"curva: {int(info['curva'])}", (18, 154), F, 0.7, (255, 255, 255), 2)
    if info["score"] is not None:
        cv2.putText(out, f"score: {int(info['score'])}", (18, 184), F, 0.7, (255, 255, 255), 2)
