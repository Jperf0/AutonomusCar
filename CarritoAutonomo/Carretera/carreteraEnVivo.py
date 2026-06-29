"""
carreteraEnVivo.py
==================
Runner en vivo (camara) o sobre archivo de video para la deteccion de
carretera. Toda la logica de vision esta en deteccion_carretera.py.

Ejemplos
--------
  # Camara por defecto (indice 0)
  python carreteraEnVivo.py

  # Probar con un video descargado, a su velocidad real, y guardarlo anotado
  python carreteraEnVivo.py --source ~/Downloads/carretera.mp4 --save salida.mp4

  # Camara del carrito reflejada y rotada
  python carreteraEnVivo.py --source 0 --mirror --rotate 180

Teclas
------
  q / ESC : salir
  m       : mostrar/ocultar la mascara binaria
  r       : reiniciar la calibracion de color
  espacio : pausa / reanudar
  n / ->  : avanzar un frame (estando en pausa)
"""

import argparse
import os
import sys
import threading
import time

import cv2

import deteccion_carretera as D


# ===================== FUENTES DE VIDEO =====================
def es_archivo(source):
    """True si la fuente es un archivo local (no un indice de camara ni una URL de stream)."""
    if isinstance(source, int):
        return False
    if "://" in source:                      # rtsp://, http://, etc. -> stream
        return False
    return os.path.exists(source)


def parse_source(source_txt):
    return int(source_txt) if source_txt.isdigit() else source_txt


def seleccionar_backend(nombre, source):
    if nombre == "avfoundation" and hasattr(cv2, "CAP_AVFOUNDATION"):
        return cv2.CAP_AVFOUNDATION
    if nombre == "v4l2" and hasattr(cv2, "CAP_V4L2"):
        return cv2.CAP_V4L2
    if nombre == "dshow" and hasattr(cv2, "CAP_DSHOW"):
        return cv2.CAP_DSHOW
    if nombre == "ffmpeg" and hasattr(cv2, "CAP_FFMPEG"):
        return cv2.CAP_FFMPEG
    if nombre == "gstreamer" and hasattr(cv2, "CAP_GSTREAMER"):
        return cv2.CAP_GSTREAMER
    if nombre == "any":
        return cv2.CAP_ANY

    # auto: los archivos van por FFMPEG; las camaras por el backend nativo del SO
    if not isinstance(source, int) and "://" not in str(source) and hasattr(cv2, "CAP_FFMPEG"):
        return cv2.CAP_FFMPEG
    if isinstance(source, int):
        if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
            return cv2.CAP_AVFOUNDATION
        if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
            return cv2.CAP_V4L2
        if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
            return cv2.CAP_DSHOW
    return cv2.CAP_ANY


class CameraStream:
    """Lector en hilo que conserva SOLO el ultimo frame (baja latencia para CAMARA en vivo)."""

    def __init__(self, source, backend, width, height, fps):
        self.source, self.backend = source, backend
        self.width, self.height, self.fps = width, height, fps
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.fin = False

    def open(self):
        self.cap = cv2.VideoCapture(self.source, self.backend)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if hasattr(cv2, "VideoWriter_fourcc"):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            return False
        with self.lock:
            self.frame = frame
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return True

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    @property
    def fps_real(self):
        return self.fps

    def release(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        if self.cap is not None:
            self.cap.release()


class FileSource:
    """Lector SECUENCIAL para archivos de video: no descarta frames y detecta el fin (EOF)."""

    def __init__(self, source, backend, loop=False):
        self.source, self.backend, self.loop = source, backend, loop
        self.cap = None
        self.fin = False

    def open(self):
        self.cap = cv2.VideoCapture(self.source, self.backend)
        if not self.cap.isOpened():
            return False
        return True

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                self.fin = True
                return None
        return frame

    @property
    def fps_real(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 0
        return fps if fps and fps > 1 else 30.0

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ===================== UTILIDADES DE FRAME =====================
def aplicar_rotacion(frame, grados):
    if grados == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if grados == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if grados == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def preparar(frame, args):
    if args.mirror:
        frame = cv2.flip(frame, 1)
    frame = aplicar_rotacion(frame, args.rotate)
    return D.resize_por_ancho(frame, args.process_width)


# Fuente por defecto: el video descargado en esta carpeta.
# Para usar la camara del carrito:  python carreteraEnVivo.py --source 0
VIDEO_POR_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")


def parse_args():
    p = argparse.ArgumentParser(description="Deteccion de carretera en vivo / sobre video")
    p.add_argument("--source", default=VIDEO_POR_DEFECTO,
                   help="Indice de camara (0,1,...), ruta de video o URL de stream. "
                        "Por defecto: video.mp4 de esta carpeta")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "any", "avfoundation", "v4l2", "dshow", "ffmpeg", "gstreamer"])
    p.add_argument("--width", type=int, default=1280, help="Ancho solicitado a la camara")
    p.add_argument("--height", type=int, default=720, help="Alto solicitado a la camara")
    p.add_argument("--fps", type=int, default=30, help="FPS solicitados a la camara")
    p.add_argument("--process-width", type=int, default=960, help="Ancho maximo para procesar")
    p.add_argument("--show-mask", action="store_true", help="Muestra la mascara binaria")
    p.add_argument("--mirror", action="store_true", help="Refleja horizontalmente")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--save", default=None, help="Ruta para guardar el video anotado (ej: salida.mp4)")
    p.add_argument("--loop", action="store_true", help="Reinicia el video al terminar (solo archivos)")
    return p.parse_args()


# ===================== BUCLE PRINCIPAL =====================
def main():
    args = parse_args()
    source = parse_source(args.source)
    backend = seleccionar_backend(args.backend, source)
    archivo = es_archivo(source)

    cv2.setUseOptimized(True)
    if hasattr(cv2, "setNumThreads"):
        cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))

    if archivo:
        stream = FileSource(source, backend, loop=args.loop)
        modo = "archivo"
    else:
        stream = CameraStream(source, backend, args.width, args.height, args.fps)
        modo = "camara"

    if not stream.open():
        print(f"No se pudo abrir la fuente ({modo}): {source}")
        return

    cfg = D.Config()
    estado = D.EstadoDetector()
    mostrar_mask = args.show_mask
    fps_ema = None
    mask_abierta = False
    pausa = False
    writer = None
    delay_base = max(1, int(1000.0 / stream.fps_real)) if archivo else 1

    print(f"Fuente: {source} ({modo}, ~{stream.fps_real:.0f} fps)")
    print("Teclas: q/ESC salir | m mascara | r recalibrar | espacio pausa | n avanzar")

    try:
        while True:
            if not pausa:
                frame = stream.read()
                if frame is None:
                    if archivo and stream.fin:
                        print("Fin del video.")
                        break
                    time.sleep(0.005)
                    continue

                frame = preparar(frame, args)
                t0 = time.perf_counter()
                out, mask, info = D.detectar(frame, estado, cfg)
                dt = max(time.perf_counter() - t0, 1e-6)
                fps_ema = D._ema(fps_ema, 1.0 / dt, 0.15)

                cv2.putText(out, f"fps: {fps_ema:.1f}", (18, out.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if args.save:
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        fps_out = stream.fps_real if archivo else (fps_ema or 20.0)
                        writer = cv2.VideoWriter(args.save, fourcc, fps_out,
                                                 (out.shape[1], out.shape[0]))
                    writer.write(out)

                cv2.imshow("Carretera en vivo", out)
                if mostrar_mask:
                    cv2.imshow("Mascara carretera", mask)
                    mask_abierta = True
                elif mask_abierta:
                    cv2.destroyWindow("Mascara carretera")
                    mask_abierta = False

                # ritmo: en archivo, respeta los fps reales descontando el proceso
                delay = max(1, delay_base - int(dt * 1000)) if archivo else 1
            else:
                delay = 50  # en pausa, sigue atendiendo el teclado

            key = cv2.waitKey(delay) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("m"):
                mostrar_mask = not mostrar_mask
            elif key == ord("r"):
                estado.reset()
            elif key == ord(" "):
                pausa = not pausa
            elif key in (ord("n"), 83) and pausa:   # 83 = flecha derecha
                pausa = False
                # se procesa un frame y se vuelve a pausar
                frame = stream.read()
                if frame is not None:
                    frame = preparar(frame, args)
                    out, mask, _ = D.detectar(frame, estado, cfg)
                    cv2.imshow("Carretera en vivo", out)
                    if mostrar_mask:
                        cv2.imshow("Mascara carretera", mask)
                pausa = True
    finally:
        stream.release()
        if writer is not None:
            writer.release()
            print(f"Video guardado en: {args.save}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
