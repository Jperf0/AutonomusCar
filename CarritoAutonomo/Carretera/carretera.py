"""
carretera.py
============
Prueba la deteccion de carretera sobre UNA imagen estatica. Toda la logica
de vision esta en deteccion_carretera.py (compartida con carreteraEnVivo.py).

Uso:
  python carretera.py                      # usa la imagen por defecto de abajo
  python carretera.py ruta/a/imagen.jpg    # usa otra imagen
"""

import sys

import cv2

import deteccion_carretera as D

# imagen por defecto si no se pasa argumento
RUTA = "/Users/joshua/Documents/CarritoAutonomo/Carretera/pista_curva.jpg"


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else RUTA
    img = cv2.imread(ruta)
    if img is None:
        print(f"No se pudo abrir la imagen: {ruta}")
        return

    img = D.resize_por_ancho(img, 960)
    estado = D.EstadoDetector()
    out, mask, info = D.detectar(img, estado, D.Config())

    print(f"decision  : {info['decision']}")
    print(f"confianza : {info['confianza']:.2f}")
    print(f"muestras  : {info['muestras']}/{info['n_filas']}")
    if info["error"] is not None:
        print(f"error     : {int(info['error'])}")
        print(f"curva     : {int(info['curva'])}")
        print(f"score     : {int(info['score'])}")

    cv2.imshow("resultado", out)
    cv2.imshow("mascara", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
