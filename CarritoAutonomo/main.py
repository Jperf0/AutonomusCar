"""
main.py
=======
Carrito autonomo: SEGUIDOR DE CARRIL + SEMAFORO en un solo script.

Una sola camara (la de la Raspberry) alimenta los dos detectores:
  - La carretera/carril se detecta en la franja inferior (deteccion_lineas.py).
  - El semaforo se detecta por color en todo el cuadro (semaforoRaspberry.py).

Logica de control combinada:
  - ROJO              -> DETENERSE (el semaforo manda sobre el carril).
  - AMARILLO          -> REDUCIR, sigue el carril.
  - VERDE / sin sem.  -> AVANZAR siguiendo el carril.
  - Carril perdido    -> BUSCAR: retrocede un poco hasta reencontrar la carretera
                         (ambiente controlado: si la perdio es que se paso).

El comando se mapea a un comando del ESP8266 (forward/left/right/.../stop + PWM)
y se envia por WiFi con --esp.

Pipeline completo:
  Raspberry (camara) --MJPEG--> esta Mac (vision+decision) --WiFi--> ESP8266 --> motores

Uso:
  python main.py                          # SOLO VISION (no mueve el carro): para probar
  python main.py --esp --fases            # AUTONOMO por PULSOS (recomendado)
  python main.py --esp                    # autonomo continuo
  python main.py --source 0               # webcam local
  python main.py --source Carretera/video.mp4 --save salida.mp4
  python main.py --mirror --rotate 180    # segun como montes la camara

Seguridad (--esp): el carro se DETIENE al pausar (espacio), si se pierde la
camara, y siempre al salir. Sin --esp no se envia nada (modo prueba).

Teclas: q/ESC salir | m mascara | r recalibrar | espacio pausa+stop | s captura
"""

import argparse
import os
import sys
import threading
import time

import cv2

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "Carretera"))
sys.path.insert(0, os.path.join(RAIZ, "Semaforo"))

import deteccion_lineas as road           # noqa: E402  (por defecto: carril por LINEAS blancas)
import deteccion_carretera as road_color  # noqa: E402  (alternativa: por color del asfalto)
import carreteraEnVivo as vid             # noqa: E402  (CameraStream, FileSource, helpers)
import semaforoRaspberry as sem           # noqa: E402  (detectar_foco, Decisor, ...)


# decision de carril -> (giro numerico, etiqueta corta). giro: - izquierda, + derecha
STEER = {
    "gira izquierda": (-1.0, "izq fuerte"),
    "izquierda suave": (-0.5, "izq suave"),
    "sigue recto": (0.0, "recto"),
    "derecha suave": (0.5, "der suave"),
    "gira derecha": (1.0, "der fuerte"),
}


# ======================= ENVIO AL ESP8266 (WiFi) =======================
ESP8266_IP = "192.168.1.195"
VEL_MIN_ESP = 65         # PWM minimo para que el carrito realmente se mueva
VEL_MAX_ESP = 70         # PWM maximo en modo autonomo
INVERTIR_ADELANTE_ATRAS = True   # el motor esta cableado al reves (forward<->backward)

# busqueda de carretera (reversa) cuando se pierde el carril
VEL_BUSCAR = 0.7         # "velocidad" (0..1) de la reversa de busqueda
MAX_BUSCAR_S = 5.0       # tiempo maximo retrocediendo antes de rendirse (stop)

# giro numerico (de STEER) -> comando del ESP
GIRO_A_CMD = {-1.0: "left", -0.5: "left_soft", 0.0: "forward", 0.5: "right_soft", 1.0: "right"}


# ---- anti-atasco: si lleva rato con el MISMO comando sin avanzar (por el peso),
#      sube el PWM poco a poco. Aplica a TODO movimiento: avanzar, reversa y giros ----
tiempo_inicio_mov = 0.0
ultimo_comando_mov = None


def cmd_a_esp(cmd):
    """Comando de motor (vel 0..1, giro -1..1) -> (comando_esp, pwm 0..255)."""
    global tiempo_inicio_mov, ultimo_comando_mov

    if cmd["vel"] <= 0.0:
        ultimo_comando_mov = None
        return "stop", 0

    if cmd.get("modo") == "buscar":
        comando_esp = "backward"             # reversa para reencontrar la carretera
    else:
        comando_esp = GIRO_A_CMD.get(cmd["giro"], "forward")

    # Potencia normal usando los limites globales
    pwm = int(round(VEL_MIN_ESP + cmd["vel"] * (VEL_MAX_ESP - VEL_MIN_ESP)))

    # ANTI-ATASCO (incluye AVANZAR): al cambiar de comando se reinicia el cronometro;
    # si lleva rato con el mismo comando, sube +12 PWM por segundo atascado (tope 255).
    if comando_esp != ultimo_comando_mov:
        ultimo_comando_mov = comando_esp
        tiempo_inicio_mov = time.time()
    tiempo_atascado = time.time() - tiempo_inicio_mov
    if tiempo_atascado > 0.8:
        pwm = min(255, pwm + int((tiempo_atascado - 0.8) * 12))   # rampa: +12 PWM / s

    return comando_esp, pwm


class ControlESP:
    """Envia comandos al ESP8266 en un hilo aparte (para no frenar la vision) y
    corrige la inversion adelante/atras.

    Modo FASES (recomendado): en vez de manejar continuo, ejecuta cada decision
    como un PULSO corto y luego PARA un momento para que la vision re-evalue con
    el carro quieto:  [mover pulso] -> [parar y re-checar] -> [mover pulso] -> ...
    Los giros usan un pulso mas corto que los avances. Si la decision cambia a
    'stop' (rojo), obedece de inmediato aunque sea a mitad de pulso."""

    def __init__(self, ip, periodo=0.12, fases=False,
                 pulso_avance=0.40, pulso_giro=0.20, pausa=0.30):
        import requests                       # solo se importa si se usa --esp
        self._requests = requests
        self.url = f"http://{ip}/cmd"
        self.periodo = periodo
        self.fases = fases
        self.pulso_avance = pulso_avance
        self.pulso_giro = pulso_giro
        self.pausa = pausa
        self.cmd = ("stop", 0)
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.ok = None

    def set(self, comando, pwm):
        with self.lock:
            self.cmd = (comando, pwm)

    def _corregir(self, comando):
        if INVERTIR_ADELANTE_ATRAS:
            if comando == "forward":
                return "backward"
            if comando == "backward":
                return "forward"
        return comando

    def _enviar(self, comando, pwm):
        try:
            r = self._requests.get(self.url, params={"m": self._corregir(comando), "speed": pwm},
                                   timeout=0.2)
            self.ok = r.ok
        except Exception:
            self.ok = False

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            with self.lock:
                comando, pwm = self.cmd

            # modo continuo (o parado): solo mantener vivo el comando actual
            if not self.fases or comando == "stop":
                self._enviar(comando, pwm)
                time.sleep(self.periodo)
                continue

            # --- MODO FASES ---
            es_giro = comando in ("left", "right", "left_soft", "right_soft")
            pulso = self.pulso_giro if es_giro else self.pulso_avance
            # FASE 1: ejecutar el pulso (se mantiene el MISMO comando todo el pulso)
            t0 = time.monotonic()
            while self.running and (time.monotonic() - t0) < pulso:
                with self.lock:
                    c_now = self.cmd[0]
                if c_now == "stop":           # rojo -> parar ya
                    break
                self._enviar(comando, pwm)
                time.sleep(self.periodo)
            # FASE 2: parar y dejar que la vision re-evalue con el carro quieto
            self._enviar("stop", 0)
            t0 = time.monotonic()
            while self.running and (time.monotonic() - t0) < self.pausa:
                time.sleep(self.periodo)

    def detener(self):
        self.set("stop", 0)
        self._enviar("stop", 0)

    def cerrar(self):
        self.running = False
        self.detener()
        if self.thread:
            self.thread.join(timeout=0.5)


# ---- estado del modo busqueda (reversa) ----
_buscando = False
_tiempo_buscar = 0.0


def combinar(road_info, estado_sem):
    
    global _buscando, _tiempo_buscar
    dec = road_info["decision"]

    if estado_sem == "rojo":
        _buscando = False
        return dict(vel=0.0, giro=0.0, accion="DETENERSE (rojo)", color=(0, 0, 255))

    if dec in STEER:                          # carril claro -> manejar normal
        _buscando = False
        giro, etiqueta = STEER[dec]
        if estado_sem == "amarillo":
            return dict(vel=0.40, giro=giro, accion=f"REDUCIR + {etiqueta}", color=(0, 255, 255))
        return dict(vel=0.85, giro=giro, accion=f"AVANZAR + {etiqueta}", color=(0, 255, 0))

    if dec == "buscando carril" and MAX_BUSCAR_S > 0:   # carretera perdida -> BUSCAR con reversa
        if not _buscando:
            _buscando = True
            _tiempo_buscar = time.time()
        if time.time() - _tiempo_buscar > MAX_BUSCAR_S:
            return dict(vel=0.0, giro=0.0, accion="PERDIDO (stop)", color=(0, 0, 255))
        return dict(vel=VEL_BUSCAR, giro=0.0, accion="BUSCANDO (reversa)",
                    color=(0, 140, 255), modo="buscar")

    # incierto / no detectado (transitorio): esperar quieto
    return dict(vel=0.0, giro=0.0, accion="ALTO (sin carril)", color=(0, 165, 255))


def dibujar_panel(out, estado_sem, road_info, cmd, fps):
    h, w = out.shape[:2]
    # indicador de semaforo (circulo arriba a la derecha)
    cs = sem.COLOR_BGR.get(estado_sem, (200, 200, 200))
    cv2.circle(out, (w - 34, 30), 16, cs, -1)
    cv2.circle(out, (w - 34, 30), 16, (255, 255, 255), 1)

    # barra inferior con el estado combinado y el comando de motor
    barra = 64
    cv2.rectangle(out, (0, h - barra), (w, h), (0, 0, 0), -1)
    conf = road_info.get("confianza", 0.0)
    cv2.putText(out, f"SEMAFORO: {estado_sem.upper()}    CARRIL: {road_info['decision']} ({conf:.2f})",
                (14, h - barra + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    c_esp, pwm = cmd_a_esp(cmd)
    cv2.putText(out, f"MOTOR: {cmd['accion']}  ->  ESP: {c_esp} ({pwm})   fps={fps:.0f}",
                (14, h - barra + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cmd["color"], 2)
    return out


def procesar(frame, estado, cfg, decisor):
    # 1) CARRETERA (dibuja banda, linea central y flecha en la franja inferior)
    out, mask, road_info = road.detectar(frame, estado, cfg, dibujar=True)

    # 2) SEMAFORO (sobre el cuadro limpio, no sobre el ya dibujado)
    caja, color, c_conf = sem.detectar_foco(frame)
    estado_sem = decisor.update(color, c_conf)
    if caja is not None and color is not None:
        x1, y1, x2, y2 = caja
        c = sem.COLOR_BGR.get(color, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3)
        cv2.putText(out, f"{color} {c_conf:.2f}", (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

    # 3) COMANDO combinado
    cmd = combinar(road_info, estado_sem)
    return out, mask, road_info, estado_sem, cmd


def parse_args():
    p = argparse.ArgumentParser(description="Carrito autonomo: carril + semaforo")
    p.add_argument("--source", default=sem.URL_RASPBERRY,
                   help="Stream (def: Raspberry), indice de camara, video o imagen")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "any", "avfoundation", "v4l2", "dshow", "ffmpeg", "gstreamer"])
    p.add_argument("--metodo", choices=["lineas", "color"], default="lineas",
                   help="Deteccion de carril: 'lineas' (blancas) o 'color' (asfalto)")
    p.add_argument("--process-width", type=int, default=960, help="Ancho maximo para procesar")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--show-mask", action="store_true", help="Muestra la mascara del carril")
    p.add_argument("--save", default=None, help="Guardar video anotado")
    p.add_argument("--loop", action="store_true", help="Reiniciar el video al terminar (archivos)")
    p.add_argument("--esp", action="store_true", help="Enviar comandos al ESP8266 (modo autonomo real)")
    p.add_argument("--esp-ip", default=ESP8266_IP, help="IP del ESP8266")
    p.add_argument("--fases", action="store_true",
                   help="Control por PULSOS: mueve un poco, para, re-evalua (no se pasa de las curvas)")
    p.add_argument("--pulso-avance", type=int, default=400, help="ms de avance por pulso (modo fases)")
    p.add_argument("--pulso-giro", type=int, default=200, help="ms de giro por pulso (modo fases)")
    p.add_argument("--pausa", type=int, default=300, help="ms parado entre pulsos para re-evaluar")
    p.add_argument("--vel-max", type=int, default=VEL_MAX_ESP, help="PWM maximo")
    p.add_argument("--vel-min", type=int, default=VEL_MIN_ESP, help="PWM minimo para que arranque")
    p.add_argument("--buscar-s", type=float, default=MAX_BUSCAR_S,
                   help="segundos maximos de reversa de busqueda (0 = desactiva)")
    return p.parse_args()


def main():
    global road, VEL_MIN_ESP, VEL_MAX_ESP, MAX_BUSCAR_S
    args = parse_args()
    if args.metodo == "color":
        road = road_color
    VEL_MIN_ESP, VEL_MAX_ESP = args.vel_min, args.vel_max
    MAX_BUSCAR_S = args.buscar_s
    source = vid.parse_source(args.source)
    backend = vid.seleccionar_backend(args.backend, source)
    archivo = vid.es_archivo(source)

    cv2.setUseOptimized(True)

    cfg = road.Config()
    estado = road.EstadoDetector()
    decisor = sem.Decisor()
    writer = None
    fps_ema = None
    mask_abierta = False
    estado_prev = None
    pausa = False
    n_guardado = 0
    frame = out = mask = None

    # conexion con el ESP8266 (solo si --esp)
    esp = None
    if args.esp:
        try:
            esp = ControlESP(args.esp_ip, fases=args.fases,
                             pulso_avance=args.pulso_avance / 1000.0,
                             pulso_giro=args.pulso_giro / 1000.0,
                             pausa=args.pausa / 1000.0)
            esp.start()
            modo = (f"FASES (avance {args.pulso_avance}ms / giro {args.pulso_giro}ms / "
                    f"pausa {args.pausa}ms)") if args.fases else "continuo"
            print(f"ESP8266 en {args.esp_ip} -> autonomo {modo}, vel {args.vel_min}-{args.vel_max}")
        except Exception as e:
            print("No se pudo iniciar el ESP8266:", e)
            esp = None

    # --- imagen unica (prueba rapida) ---
    if sem.es_imagen(args.source):
        frame = cv2.imread(args.source)
        if frame is None:
            print("No se pudo abrir la imagen:", args.source)
            return
        frame = vid.preparar(frame, args)
        for _ in range(decisor.n):
            out, mask, rinfo, est_sem, cmd = procesar(frame.copy(), estado, cfg, decisor)
        print(f"CARRIL={rinfo['decision']}  SEMAFORO={est_sem}  ->  {cmd['accion']}")
        cv2.imshow("Carrito (carril + semaforo)", dibujar_panel(out, est_sem, rinfo, cmd, 0))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # --- video / camara / stream ---
    if archivo:
        stream = vid.FileSource(source, backend, loop=args.loop)
        delay_base = 1
    else:
        stream = vid.CameraStream(source, backend, 1280, 720, 30)
    if not stream.open():
        print("No se pudo abrir la fuente:", args.source)
        return
    if archivo:
        delay_base = max(1, int(1000.0 / stream.fps_real))

    print(f"Fuente: {args.source}  ({'archivo' if archivo else 'camara/stream'})")
    print("Teclas: q/ESC salir | m mascara | r recalibrar | espacio pausa | s captura")
    try:
        while True:
            if not pausa:
                frame = stream.read()
                if frame is None:
                    if archivo and getattr(stream, "fin", False):
                        print("Fin del video.")
                        break
                    if esp is not None:
                        esp.set("stop", 0)        # sin imagen -> no manejar a ciegas
                    time.sleep(0.005)
                    continue
                frame = vid.preparar(frame, args)

                t0 = time.perf_counter()
                out, mask, rinfo, est_sem, cmd = procesar(frame, estado, cfg, decisor)
                dt = max(time.perf_counter() - t0, 1e-6)
                fps_ema = road._ema(fps_ema, 1.0 / dt, 0.15)

                dibujar_panel(out, est_sem, rinfo, cmd, fps_ema)

                if esp is not None:                       # enviar al carrito
                    c_esp, pwm = cmd_a_esp(cmd)
                    esp.set(c_esp, pwm)

                if est_sem != estado_prev:
                    print(f"[{time.strftime('%H:%M:%S')}] SEMAFORO={est_sem} -> {cmd['accion']}")
                    estado_prev = est_sem

                if args.save:
                    if writer is None:
                        fps_out = stream.fps_real if archivo else (fps_ema or 20.0)
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps_out, (out.shape[1], out.shape[0]))
                    writer.write(out)

                cv2.imshow("Carrito (carril + semaforo)", out)
                if args.show_mask:
                    cv2.imshow("Mascara carril", mask)
                    mask_abierta = True
                elif mask_abierta:
                    cv2.destroyWindow("Mascara carril")
                    mask_abierta = False

                delay = max(1, delay_base - int(dt * 1000)) if archivo else 1
            else:
                delay = 50

            key = cv2.waitKey(delay) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("m"):
                args.show_mask = not args.show_mask
            elif key == ord("r"):
                estado.reset()
            elif key == ord(" "):
                pausa = not pausa
                if pausa and esp is not None:
                    esp.detener()                 # pausa -> parar el carrito
            elif key == ord("s") and frame is not None:
                cv2.imwrite(f"captura_{n_guardado:02d}_frame.png", frame)
                cv2.imwrite(f"captura_{n_guardado:02d}_anotada.png", out)
                cv2.imwrite(f"captura_{n_guardado:02d}_mascara.png", mask)
                print(f"Guardado captura_{n_guardado:02d}_(frame/anotada/mascara).png")
                n_guardado += 1
    finally:
        if esp is not None:
            esp.cerrar()                          # SIEMPRE deja el carrito detenido
        stream.release()
        if writer is not None:
            writer.release()
            print("Video guardado en:", args.save)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
