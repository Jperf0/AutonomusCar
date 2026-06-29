from flask import Flask, Response, render_template_string, request, jsonify
import requests
import webbrowser
import threading
import time

# ======================================================
# CONFIGURACIÓN
# ======================================================

ESP8266_IP = "192.168.1.195"

# Cambia esta IP solo si la Raspberry cambia de dirección.
RASPBERRY_STREAM = "http://192.168.1.194:5000/video_feed"

ESP_URL = f"http://{ESP8266_IP}"

# El motor esta cableado al reves: "forward" lo manda atras y "backward" adelante.
# Se corrige aqui (en un solo lugar) intercambiando los dos comandos.
INVERTIR_ADELANTE_ATRAS = True


def corregir_comando(comando):
    if INVERTIR_ADELANTE_ATRAS:
        if comando == "forward":
            return "backward"
        if comando == "backward":
            return "forward"
    return comando


app = Flask(__name__)


# ======================================================
# COMUNICACIÓN CON EL ESP8266
# ======================================================

def mandar_comando(comando, velocidad=140):
    """
    Envía comandos al ESP8266:
    forward, backward, left, right,
    left_soft, right_soft, stop
    """
    try:
        respuesta = requests.get(
            f"{ESP_URL}/cmd",
            params={
                "m": corregir_comando(comando),
                "speed": velocidad
            },
            timeout=0.35
        )

        return {
            "ok": respuesta.ok,
            "respuesta": respuesta.text
        }

    except requests.RequestException as error:
        print("Error comunicando con ESP8266:", error)

        return {
            "ok": False,
            "respuesta": str(error)
        }


# ======================================================
# INTERFAZ WEB
# ======================================================

HTML = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Carrito Autónomo - Control Manual</title>

<style>
    body {
        margin: 0;
        background: #101218;
        color: white;
        font-family: Arial, Helvetica, sans-serif;
        text-align: center;
    }

    h1 {
        margin-bottom: 5px;
    }

    .subtitle {
        color: #b9c1ce;
        margin-top: 0;
    }

    .layout {
        display: flex;
        justify-content: center;
        align-items: flex-start;
        gap: 28px;
        flex-wrap: wrap;
        padding: 20px;
    }

    .camera-box {
        background: #1b2029;
        border-radius: 16px;
        padding: 14px;
        box-shadow: 0 0 20px rgba(0, 255, 150, 0.15);
    }

    .camera-box img {
        width: min(760px, 92vw);
        border-radius: 10px;
        border: 3px solid #00d985;
        display: block;
    }

    .controls {
        background: #1b2029;
        border-radius: 16px;
        padding: 22px;
        min-width: 290px;
    }

    .grid {
        display: grid;
        grid-template-columns: repeat(3, 92px);
        gap: 12px;
        justify-content: center;
        margin-top: 16px;
    }

    button {
        border: none;
        border-radius: 14px;
        padding: 18px 8px;
        font-size: 24px;
        font-weight: bold;
        cursor: pointer;
        color: white;
        background: #333b49;
        transition: 0.12s;
    }

    button:hover {
        background: #00a86b;
        transform: scale(1.04);
    }

    button:active {
        transform: scale(0.95);
        background: #00d985;
    }

    .stop {
        background: #c62828;
    }

    .stop:hover {
        background: #ef4444;
    }

    .speed {
        margin-top: 22px;
        width: 90%;
    }

    #estado {
        margin-top: 18px;
        font-size: 18px;
        color: #00e68a;
        min-height: 25px;
    }

    .help {
        color: #b9c1ce;
        font-size: 14px;
        margin-top: 16px;
        line-height: 1.5;
    }
</style>
</head>

<body>

<h1>🚗 Carrito autónomo — Control manual</h1>
<p class="subtitle">Cámara Raspberry Pi + ESP8266 WiFi</p>

<div class="layout">

    <div class="camera-box">
        <img src="{{ stream_url }}" alt="Cámara del carrito">
    </div>

    <div class="controls">
        <h2>Control</h2>

        <div class="grid">
            <div></div>
            <button id="forward">▲</button>
            <div></div>

            <button id="left">◀</button>
            <button class="stop" id="stop">STOP</button>
            <button id="right">▶</button>

            <div></div>
            <button id="backward">▼</button>
            <div></div>
        </div>

        <div class="speed">
            <p>Velocidad: <span id="speedValue">140</span></p>

            <input
                id="speed"
                type="range"
                min="60"
                max="255"
                value="140"
                step="5"
                style="width: 100%;"
            >
        </div>

        <div id="estado">Estado: detenido</div>

        <p class="help">
            Teclado:<br>
            W / ↑ avanzar<br>
            S / ↓ retroceder<br>
            A / ← izquierda<br>
            D / → derecha<br>
            Espacio = STOP
        </p>
    </div>

</div>

<script>
let comandoActivo = null;
let repetidor = null;

const estado = document.getElementById("estado");
const speedSlider = document.getElementById("speed");
const speedValue = document.getElementById("speedValue");

speedSlider.addEventListener("input", () => {
    speedValue.textContent = speedSlider.value;
});

function velocidadActual() {
    return speedSlider.value;
}

async function enviar(comando) {
    try {
        const respuesta = await fetch(
            `/control?m=${comando}&speed=${velocidadActual()}`
        );

        const datos = await respuesta.json();

        if (datos.ok) {
            estado.textContent =
                `Estado: ${comando} | velocidad ${velocidadActual()}`;
            estado.style.color = "#00e68a";
        } else {
            estado.textContent = "ESP8266 no respondió";
            estado.style.color = "#ff5c5c";
        }

    } catch (error) {
        estado.textContent = "Error de conexión con ESP8266";
        estado.style.color = "#ff5c5c";
    }
}

function iniciar(comando) {
    if (comandoActivo === comando) return;

    detener();
    comandoActivo = comando;

    enviar(comando);

    // Repite la orden para mantener vivo el comando.
    repetidor = setInterval(() => {
        enviar(comando);
    }, 180);
}

function detener() {
    if (repetidor !== null) {
        clearInterval(repetidor);
        repetidor = null;
    }

    comandoActivo = null;
    enviar("stop");
}

function configurarBoton(id, comando) {
    const boton = document.getElementById(id);

    boton.addEventListener("mousedown", () => iniciar(comando));
    boton.addEventListener("mouseup", detener);
    boton.addEventListener("mouseleave", detener);

    boton.addEventListener("touchstart", (e) => {
        e.preventDefault();
        iniciar(comando);
    });

    boton.addEventListener("touchend", (e) => {
        e.preventDefault();
        detener();
    });
}

configurarBoton("forward", "forward");
configurarBoton("backward", "backward");
configurarBoton("left", "left");
configurarBoton("right", "right");

document.getElementById("stop").addEventListener("click", detener);

window.addEventListener("keydown", (e) => {
    if (e.repeat) return;

    if (e.key === "w" || e.key === "ArrowUp") {
        iniciar("forward");
    }

    if (e.key === "s" || e.key === "ArrowDown") {
        iniciar("backward");
    }

    if (e.key === "a" || e.key === "ArrowLeft") {
        iniciar("left");
    }

    if (e.key === "d" || e.key === "ArrowRight") {
        iniciar("right");
    }

    if (e.key === " ") {
        e.preventDefault();
        detener();
    }
});

window.addEventListener("keyup", (e) => {
    const teclas = [
        "w", "a", "s", "d",
        "ArrowUp", "ArrowDown",
        "ArrowLeft", "ArrowRight"
    ];

    if (teclas.includes(e.key) || teclas.includes(e.key.toLowerCase())) {
        detener();
    }
});

window.addEventListener("blur", detener);
window.addEventListener("beforeunload", detener);
</script>

</body>
</html>
"""


# ======================================================
# RUTAS FLASK
# ======================================================

@app.route("/")
def inicio():
    return render_template_string(
        HTML,
        stream_url=RASPBERRY_STREAM
    )


@app.route("/control")
def control():
    comando = request.args.get("m", "stop")
    velocidad = request.args.get("speed", "140", type=int)

    comandos_validos = {
        "forward",
        "backward",
        "left",
        "right",
        "left_soft",
        "right_soft",
        "stop"
    }

    if comando not in comandos_validos:
        comando = "stop"

    velocidad = max(0, min(255, velocidad))

    resultado = mandar_comando(comando, velocidad)

    return jsonify({
        "ok": resultado["ok"],
        "command": comando,
        "speed": velocidad,
        "esp_response": resultado["respuesta"]
    })


# ======================================================
# INICIO
# ======================================================

def abrir_navegador():
    time.sleep(1)
    webbrowser.open("http://127.0.0.1:5050")


if __name__ == "__main__":
    print("Panel de control disponible en:")
    print("http://127.0.0.1:5050")

    threading.Thread(
        target=abrir_navegador,
        daemon=True
    ).start()

    app.run(
        host="127.0.0.1",
        port=5050,
        debug=False
    )