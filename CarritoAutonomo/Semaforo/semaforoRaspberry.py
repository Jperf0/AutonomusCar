"""
semaforoRaspberry.py
====================
Deteccion de semaforo + decision avanzar/parar para el carrito autonomo.

NO depende de YOLO (que no localizaba bien el semaforo). Detecta el foco
encendido directamente por color, de forma robusta ante:

  - El nucleo del LED se SOBREEXPONE a blanco  -> se ignora el nucleo y se
    lee el HALO de color que lo rodea (que si conserva el color real).
  - La escena tiene piso/tapete VERDE y paredes brillantes -> el foco se
    distingue porque es un NUCLEO blanco-caliente (V alto) rodeado de un
    halo de color SATURADO, y ese color debe ser de semaforo (rojo/amarillo/
    verde): se descarta cualquier reflejo cian/azul/magenta del fondo.

Decision con anti-rebote temporal (varios frames coherentes para cambiar):
  verde -> AVANZAR | amarillo -> PRECAUCION | rojo -> PARAR | nada -> SIN SEMAFORO

Uso:
  python semaforoRaspberry.py                          # stream MJPEG de la Raspberry
  python semaforoRaspberry.py --source 0               # webcam local
  python semaforoRaspberry.py --source semaforo_verde.png   # validar en una imagen
  python semaforoRaspberry.py --source clip.mp4 --save salida.mp4
  python semaforoRaspberry.py --yolo                   # usar best.pt para localizar (opcional)
"""

import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

URL_RASPBERRY = "http://192.168.1.194:5000/video_feed"

# ---- parametros del detector de foco (HSV de OpenCV: H 0-179, S/V 0-255) ----
CORE_V = (252, 248)        # nucleo REVENTADO (emision real): un LED encendido satura
#                            el sensor a >=250; un lente apagado solo refleja (V<=246).
HALO_S = 60                # saturacion minima del halo de color
HALO_V = 110               # brillo minimo del halo
RING_MIN = 20              # pixeles de halo de color minimos para aceptar un foco
AREA_NUCLEO_MIN = 8
AREA_NUCLEO_MAX_FRAC = 0.20
# "vivido" = pixel emitido por el LED: muy saturado Y muy brillante a la vez.
# Esto distingue un LED encendido del glare sobre piso/tapete verde (que es
# blanco donde brilla y verde opaco donde no, pero nunca ambos a la vez).
VIVID_S = 110
VIVID_V = 150
VIV_FRAC_MIN = 0.20        # fraccion minima del halo que debe ser "vivida"
VIV_MIN = 30               # pixeles vividos minimos para ROJO (sensible: no perder un alto)
# Para VERDE/AMARILLO el umbral es ALTO: sobre una pista verde hay glares verdes
# compactos que imitan un LED. Exigir mucha emision los descarta; perder un verde
# lejano es inofensivo (verde = avanzar = igual que sin semaforo). El rojo es
# inconfundible sobre verde, asi que se detecta con el umbral bajo.
VIV_STRONG = 1000
# un foco de semaforo es COMPACTO: si la deteccion abarca casi todo el cuadro
# no es un LED sino el fondo (p.ej. la pista verde). Se descarta.
MAX_BOX_W_FRAC = 0.60
MAX_BOX_H_FRAC = 0.60
# el nucleo de un LED es REDONDO y llena su caja (extent alto); un reflejo
# sobre pasto/borde es fino y alargado (extent bajo) -> se descarta.
CORE_EXTENT_MIN = 0.50

COLOR_BGR = {
    "rojo": (0, 0, 255),
    "amarillo": (0, 255, 255),
    "verde": (0, 255, 0),
    "sin semaforo": (200, 200, 200),
}
ACCION = {
    "rojo": "PARAR",
    "amarillo": "PRECAUCION",
    "verde": "AVANZAR",
    "sin semaforo": "SIN SEMAFORO",
}


def clasifica_hue(h):
    """Tono (0-179) -> color de semaforo, o None si no es color de semaforo."""
    if h <= 12 or h >= 160:
        return "rojo"
    if 13 <= h <= 34:
        return "amarillo"
    if 35 <= h <= 95:
        return "verde"
    return None   # cian / azul / magenta -> fondo, no es semaforo


def _hue_circular(hues):
    """Mediana circular del tono (maneja el rojo que envuelve 0/179)."""
    ang = np.deg2rad(hues.astype(np.float32) * 2.0)
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return (np.rad2deg(m) / 2.0) % 180.0


def detectar_foco(frame):
    """Localiza el foco encendido por color. Devuelve (caja, color, confianza)."""
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    halo = (S >= HALO_S) & (V >= HALO_V)
    vivido = (S >= VIVID_S) & (V >= VIVID_V)
    area_max = AREA_NUCLEO_MAX_FRAC * frame.shape[0] * frame.shape[1]

    for thr in CORE_V:
        core = ((V >= thr).astype(np.uint8)) * 255
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core, 8)

        mejor = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < AREA_NUCLEO_MIN or area > area_max:
                continue
            x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if area < CORE_EXTENT_MIN * bw * bh:    # nucleo poco compacto -> reflejo, no LED
                continue
            m = (lab == i).astype(np.uint8)
            r = max(8, int(0.8 * max(bw, bh)))
            if (bw + 2 * r) > MAX_BOX_W_FRAC * frame.shape[1] or \
               (bh + 2 * r) > MAX_BOX_H_FRAC * frame.shape[0]:
                continue       # demasiado grande para ser un foco -> fondo/pista verde
            ring_mask = (cv2.dilate(m, np.ones((r, r), np.uint8)) - m).astype(bool)
            ring = ring_mask & halo
            ncol = int(ring.sum())
            if ncol < RING_MIN:
                continue
            color = clasifica_hue(_hue_circular(H[ring]))
            if color is None:                 # descarta fondo no-semaforo (cian/azul)
                continue
            nviv = int((ring_mask & vivido).sum())
            frac_viv = nviv / max(1, ncol)
            umbral_viv = VIV_MIN if color == "rojo" else VIV_STRONG
            if frac_viv < VIV_FRAC_MIN or nviv < umbral_viv:   # brilla pero no "emite" lo suficiente
                continue
            smean = float(S[ring].mean())
            score = nviv * (0.5 + smean / 255.0)
            if mejor is None or score > mejor[0]:
                conf = float(np.clip(0.4 + 0.4 * min(frac_viv / 0.4, 1.0)
                                     + 0.2 * min(smean / 130.0, 1.0), 0.0, 1.0))
                caja = (int(max(0, x - r)), int(max(0, y - r)),
                        int(min(frame.shape[1], x + bw + r)), int(min(frame.shape[0], y + bh + r)))
                mejor = (score, color, conf, caja)
        if mejor is not None:
            return mejor[3], mejor[1], mejor[2]
    return None, None, 0.0


# ---- localizacion opcional con YOLO + clasificacion por halo de la ROI ----
def detectar_yolo(frame, model, conf):
    res = model(frame, conf=conf, verbose=False)
    if not res or res[0].boxes is None or len(res[0].boxes) == 0:
        return None, None, 0.0
    boxes = res[0].boxes
    i = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    _, color, c_conf = detectar_foco(frame[y1:y2, x1:x2])   # clasifica dentro de la caja
    return (x1, y1, x2, y2), color, c_conf


# ===================== DECISION CON ANTI-REBOTE =====================
class Decisor:
    def __init__(self, n_confirmar=4, conf_min=0.45):
        self.n = n_confirmar
        self.conf_min = conf_min
        self.buf = deque(maxlen=n_confirmar)
        self.estado = "sin semaforo"
        self.sin_deteccion = 0

    def update(self, color, confianza):
        if color is None or confianza < self.conf_min:
            self.buf.clear()
            self.sin_deteccion += 1
            if self.sin_deteccion > 30:
                self.estado = "sin semaforo"
            return self.estado
        self.sin_deteccion = 0
        self.buf.append(color)
        if len(self.buf) == self.n and len(set(self.buf)) == 1:
            self.estado = self.buf[0]
        return self.estado


# ===================== DIBUJO =====================
def dibujar(frame, caja, color, conf, estado):
    if caja is not None and color is not None:
        x1, y1, x2, y2 = caja
        c = COLOR_BGR.get(color, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3)
        cv2.putText(frame, f"{color} {conf:.2f}", (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    c = COLOR_BGR.get(estado, (200, 200, 200))
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(frame, f"SEMAFORO: {estado.upper()}  ->  {ACCION.get(estado)}", (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
    return frame


def procesar(frame, decisor, model=None, conf=0.6):
    if model is not None:
        caja, color, c_conf = detectar_yolo(frame, model, conf)
    else:
        caja, color, c_conf = detectar_foco(frame)
    estado = decisor.update(color, c_conf)
    return dibujar(frame, caja, color, c_conf, estado), estado


# ===================== ENTRADA / BUCLE =====================
def parse_args():
    p = argparse.ArgumentParser(description="Deteccion de semaforo por color + decision")
    p.add_argument("--source", default=URL_RASPBERRY,
                   help="URL del stream (def: Raspberry), indice de camara, imagen o video")
    p.add_argument("--yolo", action="store_true", help="Usar best.pt para localizar (opcional)")
    p.add_argument("--conf", type=float, default=0.50, help="Confianza minima de YOLO")
    p.add_argument("--save", default=None, help="Guardar video anotado")
    return p.parse_args()


def cargar_modelo():
    from ultralytics import YOLO
    return YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt"))


def es_imagen(s):
    return isinstance(s, str) and s.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))


def main():
    args = parse_args()
    model = cargar_modelo() if args.yolo else None
    decisor = Decisor()

    if es_imagen(args.source):
        frame = cv2.imread(args.source)
        if frame is None:
            print("No se pudo abrir la imagen:", args.source)
            return
        for _ in range(decisor.n):
            out, estado = procesar(frame.copy(), decisor, model, args.conf)
        print("Estado:", estado, "->", ACCION[estado])
        cv2.imshow("Semaforo", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    fuente = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        print("No se pudo abrir la fuente:", args.source)
        return

    writer = None
    estado_prev = None
    print("ESC para salir.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(fuente, str) and "://" in fuente:
                    print("Frame perdido; reconectando...")
                    cap.release(); time.sleep(1); cap = cv2.VideoCapture(fuente)
                    continue
                break
            out, estado = procesar(frame, decisor, model, args.conf)
            if estado != estado_prev:
                print(f"[{time.strftime('%H:%M:%S')}] {estado.upper()} -> {ACCION[estado]}")
                estado_prev = estado
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             20.0, (out.shape[1], out.shape[0]))
                writer.write(out)
            cv2.imshow("Semaforo desde Raspberry", out)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
