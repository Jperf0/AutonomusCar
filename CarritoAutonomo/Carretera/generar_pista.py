"""
generar_pista.py
================
Genera una PISTA para imprimir en lona de 2.0 x 1.0 m, disenada para que el
detector de deteccion_carretera.py la lea de forma robusta:

  - Carretera GRIS (baja saturacion) -> facil de calibrar como "carretera".
  - Fondo VERDE saturado -> la mascara de color lo rechaza.
  - Bordes BLANCOS nitidos -> frontera limpia.
  - Circuito CERRADO con curvas a izquierda y derecha (sin cruces).

Salidas (vector, tamano fisico exacto): pista_lona.pdf / .svg
        (raster de vista previa): pista_lona.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle

# ---------- parametros fisicos (milimetros) ----------
LONA_W, LONA_H = 2000.0, 1000.0      # tamano de la lona
ANCHO_CARRETERA = 200.0              # ancho de la carretera (gris)
ANCHO_BORDE = 15.0                   # grosor de cada linea blanca de borde

COL_VERDE = (0.235, 0.55, 0.27)      # fondo (verde saturado)
COL_GRIS = (0.40, 0.40, 0.41)        # carretera
COL_BLANCO = (0.96, 0.96, 0.96)      # bordes

# ---------- puntos de control del eje de la carretera (mm, y hacia abajo) ----------
PTS = [
    (1000, 815),   # abajo centro
    (1480, 790),   # abajo derecha
    (1715, 610),   # derecha baja
    (1742, 405),   # derecha alta  -> extremo derecho (arco amplio)
    (1525, 240),   # arriba derecha
    (1190, 250),   # arriba: borde del chicane
    (900, 365),    # chicane: baja al infield (curva fuerte)
    (610, 250),    # arriba: sube de nuevo -> S real (ambos sentidos)
    (445, 272),    # arriba izquierda
    (272, 432),    # extremo izquierdo (arco)
    (290, 650),    # izquierda baja
    (570, 798),    # abajo izquierda
]


def catmull_rom_closed(P, n_seg=120):
    """Spline Catmull-Rom cerrada que pasa por todos los puntos P."""
    P = np.asarray(P, float)
    n = len(P)
    out = []
    t = np.linspace(0, 1, n_seg, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    for i in range(n):
        p0, p1, p2, p3 = P[(i - 1) % n], P[i], P[(i + 1) % n], P[(i + 2) % n]
        seg = 0.5 * ((2 * p1) + (-p0 + p2) * t +
                     (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                     (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        out.append(seg)
    c = np.vstack(out)
    return np.vstack([c, c[:1]])      # cerrar


def normales(c):
    d = np.gradient(c, axis=0)
    d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], axis=1)   # rotar tangente +90


def radio_min(c):
    x, y = c[:, 0], c[:, 1]
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    num = np.abs(dx * ddy - dy * ddx)
    den = (dx * dx + dy * dy) ** 1.5 + 1e-9
    curv = num / den
    r = 1.0 / (curv + 1e-9)
    return float(np.percentile(r, 1)), float(np.min(r))


def anillo(c, n, off):
    """Path de un anillo (banda) de ancho 2*off centrado en la curva c."""
    ext = c + n * off
    int = (c - n * off)[::-1]
    verts = np.vstack([ext, ext[:1], int, int[:1]])
    codes = ([Path.MOVETO] + [Path.LINETO] * (len(ext) - 1) + [Path.CLOSEPOLY] +
             [Path.MOVETO] + [Path.LINETO] * (len(int) - 1) + [Path.CLOSEPOLY])
    return Path(verts, codes)


def main():
    c = catmull_rom_closed(PTS)
    n = normales(c)
    r_p1, r_min = radio_min(c)
    print(f"radio de giro del eje:  min={r_min:.0f} mm  (1% percentil={r_p1:.0f} mm)")
    print(f"radio interior aprox.:  {r_min - ANCHO_CARRETERA/2:.0f} mm (debe ser > 0 y comodo para el carrito)")

    half_w = ANCHO_CARRETERA / 2.0
    half_wb = half_w + ANCHO_BORDE

    fig = plt.figure(figsize=(LONA_W / 25.4, LONA_H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, LONA_W)
    ax.set_ylim(0, LONA_H)
    ax.invert_yaxis()                 # y hacia abajo (coords de imagen)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Rectangle((0, 0), LONA_W, LONA_H, facecolor=COL_VERDE, edgecolor="none", zorder=0))
    ax.add_patch(PathPatch(anillo(c, n, half_wb), facecolor=COL_BLANCO, edgecolor="none", zorder=2))
    ax.add_patch(PathPatch(anillo(c, n, half_w), facecolor=COL_GRIS, edgecolor="none", zorder=3))

    base = "/Users/joshua/Documents/CarritoAutonomo/Carretera/pista_lona"
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".svg")
    fig.savefig(base + ".png", dpi=110)
    print("Generado:", base + ".pdf / .svg / .png")
    plt.close(fig)


if __name__ == "__main__":
    main()
