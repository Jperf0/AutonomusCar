from ultralytics import YOLO
import cv2
import numpy as np
import os

# Cargamos el modelo YOLO
script_dir = os.path.dirname(os.path.abspath(__file__))
model = YOLO(os.path.join(script_dir, "best.pt"))
cap = cv2.VideoCapture(0)


def detectar_color_semaforo(roi):
    if roi is None or roi.size == 0:
        return "no detectado", (255, 255, 255)

    h, w = roi.shape[:2]
    if h < 15 or w < 15:
        return "no detectado", (255, 255, 255)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # rangos HSV
    # rojo tiene dos rangos porque está en ambos extremos del hue
    rojo1_b = np.array([0, 100, 100])
    rojo1_a = np.array([10, 255, 255])
    rojo2_b = np.array([160, 100, 100])
    rojo2_a = np.array([179, 255, 255])

    amarillo_b = np.array([15, 100, 100])
    amarillo_a = np.array([40, 255, 255])

    verde_b = np.array([40, 70, 70])
    verde_a = np.array([90, 255, 255])

    # dividir ROI en 3 zonas horizontales
    z1 = hsv[0:h//3, :]
    z2 = hsv[h//3:2*h//3, :]
    z3 = hsv[2*h//3:h, :]

    # máscaras
    m_rojo1 = cv2.inRange(z1, rojo1_b, rojo1_a)
    m_rojo2 = cv2.inRange(z1, rojo2_b, rojo2_a)
    m_rojo = cv2.bitwise_or(m_rojo1, m_rojo2)

    m_amarillo = cv2.inRange(z2, amarillo_b, amarillo_a)
    m_verde = cv2.inRange(z3, verde_b, verde_a)

    # contar píxeles activos
    c_rojo = cv2.countNonZero(m_rojo)
    c_amarillo = cv2.countNonZero(m_amarillo)
    c_verde = cv2.countNonZero(m_verde)

    conteos = {
        "rojo": c_rojo,
        "amarillo": c_amarillo,
        "verde": c_verde
    }

    color = max(conteos, key=conteos.get)
    valor = conteos[color]

    # umbral mínimo para evitar ruido
    if valor < 20:
        return "no detectado", (255, 255, 255)

    if color == "rojo":
        return "rojo", (0, 0, 255)
    elif color == "amarillo":
        return "amarillo", (0, 255, 255)
    else:
        return "verde", (0, 255, 0)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        boxes = r.boxes

        if boxes is None:
            continue

        for box in boxes:
            conf = float(box.conf[0])
            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # asegurar límites válidos
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            roi = frame[y1:y2, x1:x2]

            color_txt, color_bgr = detectar_color_semaforo(roi)

            # dibujar caja
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)

            texto = f"Semaforo: {color_txt} ({conf:.2f})"
            cv2.putText(
                frame,
                texto,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color_bgr,
                2
            )

            # mostrar ROI aparte si quieres depurar
            if roi is not None and roi.size > 0:
                cv2.imshow("ROI Semaforo", roi)

    cv2.imshow("YOLO + Color", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

if detectar_color_semaforo(roi)=="rojo":
    print("El autonmovil se ha detenido por semaforo en rojo")
elif detectar_color_semaforo(roi)=="amarillo":
    print("El autonmovil ha reducido velocidad por semaforo en amarillo")
elif detectar_color_semaforo(roi)=="verde":
    print("El autonmovil puede continuar por semaforo en verde")
else:    print("Semáforo no detectado")