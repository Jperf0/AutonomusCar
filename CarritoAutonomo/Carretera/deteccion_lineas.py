"""
deteccion_lineas.py
===================
Deteccion de carril por LINEAS BLANCAS (para pista impresa satinada):

  - Linea PUNTEADA central -> se sigue para conocer la CURVA (direccion).
  - Lineas blancas de las ORILLAS -> delimitan/segmentan la carretera.

Por que asi (y no por color del asfalto): la lona satinada refleja luz y el
asfalto se ve casi tan brillante como las marcas. La clave es un TOP-HAT
morfologico, que resalta franjas finas mas brillantes que su entorno (las
lineas) y elimina las manchas anchas de reflejo (glare).

Interfaz identica a deteccion_carretera.py (Config, EstadoDetector, detectar)
para que main.py lo use sin cambios.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Config:
    roi_ini: float = 0.25          # franja inferior a procesar (mira bastante adelante)
    tophat_k: int = 25             # tamano del top-hat (mayor que el grosor de linea)
    tophat_thr: int = 28           # umbral del top-hat
    sat_max: int = 90              # las lineas son blancas: poca saturacion
    n_win: int = 14                # ventanas verticales para seguir el centro
    win_margin: int = 60           # ancho de busqueda de la ventana (px a cada lado)
    min_px_win: int = 4            # pixeles blancos minimos en una ventana
    verde_h: tuple = (32, 100)     # tono del pasto/mint (para acotar la carretera)
    verde_s_min: int = 55
    sat_carretera: int = 80        # saturacion maxima del asfalto gris (+ lineas blancas)
    val_carretera_min: int = 45    # valor minimo: excluye negro puro (sombras/cables)
    # validacion de pista: pasto VERDE saturado real que la bordea (vs piso gris-cafe)
    grass_h: tuple = (40, 85)
    grass_s_min: int = 60
    pista_verde_min: float = 0.015  # minimo de pasto en el cuadro para considerar que ES la pista
    # cruce en T (pista perpendicular): pasto ARRIBA en vez de en los lados
    cruce_pasto_arriba: float = 0.12   # pasto en la franja superior para detectar la T
    cruce_ratio: float = 1.5           # pasto_arriba debe superar a pasto_lados por este factor
    cruce_giro: str = "gira derecha"   # en este circuito el cruce siempre va a la derecha
    banda_central: float = 0.28    # fraccion de cada orilla a ignorar (busca raya solo en el centro)
    lookahead: float = 0.6         # punto de mira: 0=cerca, 1=lejos (para la decision)
    th_suave_ratio: float = 0.080  # zona muerta: offset menor a esto -> "sigue recto"
    th_fuerte_ratio: float = 0.180
    conf_min: float = 0.45
    alpha_centro: float = 0.4
    alpha_score: float = 0.3
    frames_perdido: int = 5        # frames sin carretera antes de declarar "buscando carril"
    recuperar: bool = True         # si el carro se sale pero la carretera se ve, girar hacia ella
    base_road_min: float = 0.25    # cobertura de asfalto en la franja inferior-central = "sobre la pista"


@dataclass
class EstadoDetector:
    cx_near: Optional[float] = None
    cx_far: Optional[float] = None
    score: Optional[float] = None
    perdido: int = 0

    def reset(self):
        self.cx_near = self.cx_far = self.score = None
        self.perdido = 0


def _ema(prev, nuevo, a):
    return float(nuevo) if prev is None else (1 - a) * prev + a * float(nuevo)


# ===================== MASCARA DE LINEAS BLANCAS =====================
def segmentar_carretera(img, cfg):
    """Segmenta la CARRETERA gris (asfalto + lineas blancas, ambos de BAJA
    saturacion) y devuelve la mascara de la region principal: el componente que
    toca la base del cuadro (donde esta el carro). Todo lo de color (pasto verde,
    mint, fondos) y el negro puro (sombras/cables) queda fuera.

    VALIDACION DE PISTA: la pista impresa SIEMPRE esta bordeada de PASTO verde
    saturado. Un piso/mesa gris-cafe NO tiene pasto. Si no hay suficiente pasto
    real en el cuadro, NO es la pista -> se devuelve carretera vacia (el carro
    entrara en modo busqueda/reversa en vez de creer que el piso es pista)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    pasto = (H >= cfg.grass_h[0]) & (H <= cfg.grass_h[1]) & (S >= cfg.grass_s_min)
    if float(pasto.mean()) < cfg.pista_verde_min:          # sin pasto -> no es la pista
        return np.zeros((img.shape[0], img.shape[1]), np.uint8)
    verde = (H >= cfg.verde_h[0]) & (H <= cfg.verde_h[1]) & (S >= cfg.verde_s_min)
    gris = (S <= cfg.sat_carretera) & (V >= cfg.val_carretera_min) & (~verde)
    road = gris.astype(np.uint8) * 255
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(road, 8)
    if n <= 1:
        return road
    hr, wr = road.shape
    sem = lab[hr - 6:, wr // 2 - 50:wr // 2 + 50]          # semilla: base-centro
    ids, cuenta = np.unique(sem[sem > 0], return_counts=True)
    if ids.size == 0:                                       # respaldo: el mayor de la mitad baja
        banda = lab[hr // 2:, :]
        ids, cuenta = np.unique(banda[banda > 0], return_counts=True)
        if ids.size == 0:
            return np.zeros_like(road)
    etiqueta = int(ids[np.argmax(cuenta)])
    out = np.zeros_like(road)
    out[lab == etiqueta] = 255
    return out


def mascara_lineas(img, cfg, road_mask=None):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.tophat_k, cfg.tophat_k))
    th = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, se)          # resalta lineas finas
    m = ((th >= cfg.tophat_thr) & (S <= cfg.sat_max)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if road_mask is not None:                              # IGNORAR lineas fuera del asfalto
        m = cv2.bitwise_and(m, cv2.dilate(road_mask, np.ones((9, 9), np.uint8)))
    return m


def seguir_carril(road_mask, mask, cfg, x_seed):
    """Sigue el carril combinando dos senales robustas, ventana por ventana:
      - CORREDOR de carretera (region NO-verde, entre el pasto): define los
        bordes [xl, xr] de la carretera. El verde es muy distinto => muy fiable.
      - PUNTEADA central: se busca SOLO en la banda central del corredor (se
        ignoran las orillas), asi el seguidor NUNCA se engancha a una linea de
        borde. Si no hay raya en esa fila, usa el centro del corredor (respaldo).
    Devuelve pts=[(cx, y)], bordes=[(xl, xr, y)] y es_raya=[bool] (True si el
    centro de esa fila vino de la PUNTEADA, False si fue respaldo del corredor)."""
    road = road_mask > 0
    h, w = road.shape
    wh = max(8, h // cfg.n_win)
    pts, bordes, es_raya = [], [], []
    x = int(x_seed)
    for i in range(cfg.n_win):
        y2 = h - i * wh
        y1 = max(0, y2 - wh)
        xs = np.where(road[y1:y2, :].mean(axis=0) > 0.5)[0]
        if xs.size >= 10:
            runs = np.split(xs, np.where(np.diff(xs) > 6)[0] + 1)
            elegido = max(runs, key=len)
            for run in runs:                          # seguir el tramo anterior
                if run[0] <= x <= run[-1]:
                    elegido = run
                    break
            xl, xr = int(elegido[0]), int(elegido[-1])
            ymid = (y1 + y2) // 2
            bordes.append((xl, xr, ymid))
            cx = (xl + xr) // 2                        # respaldo: centro del corredor
            raya = False
            ancho = xr - xl
            cl = int(xl + cfg.banda_central * ancho)   # banda central (excluye orillas)
            cr = int(xr - cfg.banda_central * ancho)
            # buscar la raya en una VENTANA ajustada alrededor del centro que venimos
            # siguiendo, pero siempre dentro de la banda central. Asi, aunque la
            # carretera llene el cuadro, no agarra rayas dispersas ni los bordes.
            sl = max(cl, x - cfg.win_margin)
            sr = min(cr, x + cfg.win_margin)
            if sr > sl:
                xx = np.where(mask[y1:y2, sl:sr] > 0)[1]
                if xx.size >= cfg.min_px_win:
                    cx = int(np.median(xx)) + sl
                    raya = True
            pts.append((cx, ymid))
            es_raya.append(raya)
            x = cx
        if y1 == 0:
            break
    return pts, bordes, es_raya


def _decidir(score, ths, thf):
    if score <= -thf:
        return "gira izquierda"
    if score < -ths:
        return "izquierda suave"
    if score >= thf:
        return "gira derecha"
    if score > ths:
        return "derecha suave"
    return "sigue recto"


# ===================== API PRINCIPAL =====================
def detectar(frame, estado: EstadoDetector, cfg: Config = None, dibujar: bool = True):
    if cfg is None:
        cfg = Config()
    h, w = frame.shape[:2]
    y0 = int(h * cfg.roi_ini)
    roi = frame[y0:, :]
    road_mask = segmentar_carretera(roi, cfg)          # carretera gris (componente principal)
    mask = mascara_lineas(roi, cfg, road_mask)         # lineas blancas SOLO sobre el asfalto
    hr, wr = mask.shape
    cx_img = wr // 2
    ths = max(15, int(wr * cfg.th_suave_ratio))
    thf = max(40, int(wr * cfg.th_fuerte_ratio))

    x_prev = estado.cx_near if estado.cx_near is not None else cx_img
    # centro del carril: raya central buscada SOLO sobre la carretera segmentada
    pts, corr_bordes, es_raya = seguir_carril(road_mask, mask, cfg, x_prev)

    # PRIORIDAD a la punteada central: si hay suficientes rayas reales, la
    # decision se ajusta SOLO con ellas (las orillas/respaldo no mandan).
    rayas = [p for p, r in zip(pts, es_raya) if r]
    pts_fit = rayas if len(rayas) >= 4 else pts

    info = {"decision": "no detectado", "error": None, "curva": None, "score": None,
            "confianza": 0.0, "muestras": len(rayas), "n_filas": cfg.n_win, "modo": "normal"}

    # ¿el carro esta SOBRE la carretera? (franja inferior-central con asfalto)
    base = road_mask[int(hr * 0.82):, int(wr * 0.40):int(wr * 0.60)]
    en_carretera = base.size > 0 and (base > 0).mean() > cfg.base_road_min
    road_px = int(np.count_nonzero(road_mask))
    hay_carretera = road_px > 0.04 * hr * wr
    # centroide de la carretera (filas cercanas pesan mas) = hacia donde esta la pista
    cx_road = float(cx_img)
    if road_px > 0:
        ys_r, xs_r = np.where(road_mask > 0)
        cx_road = float(np.average(xs_r, weights=(ys_r + 1.0)))

    # CRUCE EN T (pista perpendicular): la pista que cruza deja el PASTO ARRIBA
    # (su orilla lejana), no en los lados como cuando se sigue de frente. Como en
    # este circuito el cruce siempre va a la DERECHA, se fuerza ese giro.
    hsv_t = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2HSV)
    Ht, St = hsv_t[:, :, 0], hsv_t[:, :, 1]
    pasto_t = (Ht >= cfg.grass_h[0]) & (Ht <= cfg.grass_h[1]) & (St >= cfg.grass_s_min)
    pasto_arriba = float(pasto_t[:hr // 3, :].mean())
    pasto_lados = float((pasto_t[:, :wr // 4].mean() + pasto_t[:, 3 * wr // 4:].mean()) / 2)
    es_cruce_T = (hay_carretera and pasto_arriba >= cfg.cruce_pasto_arriba
                  and pasto_arriba > cfg.cruce_ratio * pasto_lados)

    vis = roi.copy() if dibujar else None
    poly = None

    # ¿buen ajuste de la punteada central?
    conf_rayas, desv_rayas = 0.0, 0.0
    cx_near_raw, cx_far_raw, err, curva = cx_img, cx_img, None, None
    if len(pts_fit) >= 4:
        ys = np.array([p[1] for p in pts_fit], float)
        xs = np.array([p[0] for p in pts_fit], float)
        poly = np.poly1d(np.polyfit(ys, xs, 2))
        residual = float(np.std(xs - poly(ys)))
        y_near, y_far = float(ys.max()), float(ys.min())
        cx_near_raw, cx_far_raw = float(poly(y_near)), float(poly(y_far))
        y_la = y_near - cfg.lookahead * (y_near - y_far)      # punto de mira
        desv_rayas = float(poly(y_la)) - cx_img
        cobertura = len(pts_fit) / cfg.n_win
        conf_rayas = float(np.clip(0.55 * cobertura + 0.45 * (1 - min(residual / (wr * 0.08), 1)), 0, 1))

    if es_cruce_T:
        # CRUCE EN T: pista perpendicular -> girar a la derecha (siempre va alli)
        estado.perdido = 0
        estado.score = _ema(estado.score, thf + 20, cfg.alpha_score)
        info.update(score=estado.score, confianza=0.8, modo="cruce-T")
        info["decision"] = cfg.cruce_giro
    elif not hay_carretera:
        # NO se ve carretera -> buscar (con histeresis: sube +1, no se reinicia de
        # golpe ante un parpadeo, asi entra y SE QUEDA en busqueda de forma estable).
        estado.perdido = min(estado.perdido + 1, cfg.frames_perdido * 3)
        if estado.perdido >= cfg.frames_perdido:
            info["decision"] = "buscando carril"
        else:
            info["decision"] = "incierto"
        if estado.perdido == cfg.frames_perdido:    # al confirmar la perdida, recalibra el centro
            estado.cx_near = estado.cx_far = estado.score = None
    elif cfg.recuperar and not en_carretera:
        # RECUPERACION: el carro se salio pero la carretera SE VE -> girar hacia ella
        # (pasa por el zoom de la camara; no hay arreglo fisico, se resuelve por software)
        estado.cx_near = _ema(estado.cx_near, cx_road, cfg.alpha_centro)
        estado.score = _ema(estado.score, cx_road - cx_img, cfg.alpha_score)
        estado.perdido = max(0, estado.perdido - 3)
        info.update(error=cx_road - cx_img, score=estado.score, confianza=0.6, modo="recuperar")
        info["decision"] = _decidir(estado.score, ths, thf)
        pts_fit = [(int(cx_road), hr - 6)]
    elif conf_rayas >= cfg.conf_min:
        # NORMAL: seguir la punteada central
        estado.cx_near = _ema(estado.cx_near, cx_near_raw, cfg.alpha_centro)
        estado.cx_far = _ema(estado.cx_far, cx_far_raw, cfg.alpha_centro)
        err = estado.cx_near - cx_img
        curva = estado.cx_far - estado.cx_near
        estado.score = _ema(estado.score, desv_rayas, cfg.alpha_score)
        estado.perdido = max(0, estado.perdido - 3)
        info.update(error=err, curva=curva, score=estado.score, confianza=conf_rayas, modo="normal")
        info["decision"] = _decidir(estado.score, ths, thf)
    else:
        # la carretera SE VE clara pero las rayas son inciertas -> centrarse en la
        # carretera (centroide) y seguir avanzando. NUNCA parar si hay carretera.
        estado.cx_near = _ema(estado.cx_near, cx_road, cfg.alpha_centro)
        estado.score = _ema(estado.score, cx_road - cx_img, cfg.alpha_score)
        estado.perdido = max(0, estado.perdido - 3)
        info.update(error=cx_road - cx_img, score=estado.score, confianza=0.5, modo="centrar")
        info["decision"] = _decidir(estado.score, ths, thf)
        pts_fit = [(int(cx_road), hr - 6)]

    if dibujar:
        _dibujar(vis, corr_bordes, pts_fit, poly, info, cx_img, hr)
        out = frame.copy()
        out[y0:, :] = vis
        cv2.line(out, (0, y0), (w, y0), (80, 80, 80), 1)
        _texto(out, info)
    else:
        out = frame
    # mascara de depuracion: carretera segmentada (gris) + lineas validas (blanco)
    debug = np.maximum((road_mask > 0).astype(np.uint8) * 90, mask)
    return out, debug, info


def _dibujar(vis, corr_bordes, pts, poly, info, cx_img, hr):
    # orillas de la carretera (segmentacion del asfalto gris) en cian
    if len(corr_bordes) >= 2:
        izq = np.array([(b[0], b[2]) for b in corr_bordes], np.int32)
        der = np.array([(b[1], b[2]) for b in corr_bordes], np.int32)
        cv2.polylines(vis, [izq], False, (255, 200, 0), 2)
        cv2.polylines(vis, [der], False, (255, 200, 0), 2)
    # centro detectado (verde) + ajuste (amarillo)
    for cx, cy in pts:
        cv2.circle(vis, (cx, cy), 5, (0, 255, 0), -1)
    if poly is not None and pts:
        ys = [p[1] for p in pts]
        for yy in np.linspace(min(ys), max(ys), 40):
            cv2.circle(vis, (int(poly(yy)), int(yy)), 2, (0, 255, 255), -1)
    cv2.line(vis, (cx_img, 0), (cx_img, hr - 1), (0, 0, 255), 1)
    # flecha de decision
    yf = hr - 26
    d = info["decision"]
    if "izquierda" in d:
        cv2.arrowedLine(vis, (cx_img, yf), (cx_img - 70, yf), (0, 255, 255), 4, tipLength=0.25)
    elif "derecha" in d:
        cv2.arrowedLine(vis, (cx_img, yf), (cx_img + 70, yf), (0, 255, 255), 4, tipLength=0.25)
    elif d == "sigue recto":
        cv2.arrowedLine(vis, (cx_img, yf), (cx_img, yf - 55), (0, 255, 255), 4, tipLength=0.25)


def _texto(out, info):
    F = cv2.FONT_HERSHEY_SIMPLEX
    conf = info["confianza"]
    c = (0, 255, 0) if conf >= 0.6 else (0, 200, 255) if conf >= 0.45 else (0, 0, 255)
    cv2.putText(out, f"decision: {info['decision']}", (18, 34), F, 0.8, (0, 255, 255), 2)
    cv2.putText(out, f"lineas: {info['muestras']}/{info['n_filas']}", (18, 64), F, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"confianza: {conf:.2f}", (18, 94), F, 0.7, c, 2)
    if info["score"] is not None:
        cv2.putText(out, f"score: {int(info['score'])}", (18, 124), F, 0.7, (255, 255, 255), 2)
    if info.get("modo") == "recuperar":
        cv2.putText(out, "RECUPERANDO PISTA ->", (18, 154), F, 0.7, (0, 140, 255), 2)
