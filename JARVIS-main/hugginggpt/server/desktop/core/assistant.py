
import json
from pathlib import Path

import requests
import speech_recognition as sr
import pyttsx3
import vosk
import pythoncom

from PySide6.QtCore import QThread, Signal

from desktop.tools.registry import ejecutar_herramienta

from desktop.memory.database import (
    inicializar_memoria,
    guardar_mensaje,
    obtener_historial,
    guardar_recuerdo,
    obtener_recuerdos,
    buscar_recuerdo
)


# ==========================================
# CONFIGURACIÓN
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "vosk-model-small-es-0.42"

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"

MICROPHONE_INDEX = 1


# ==========================================
# ASISTENTE JARVIS
# ==========================================

class JarvisAssistant(QThread):

    status_changed = Signal(str)
    text_recognized = Signal(str)
    response_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(self):
        super().__init__()

        self.running = False
        self.esperando_comando = False

        inicializar_memoria()

        # Historial de conversación
        self.historial = [
            {
                "role": "system",
                "content": (
                    "Eres JARVIS, un asistente virtual inteligente. "
                    "Responde siempre en español, de forma clara y breve. "
                    "Mantén el contexto de la conversación anterior. "
                    "En operaciones matemáticas, calcula cuidadosamente."
                )
            }
        ]

        # Recuperar recuerdos
        recuerdos = obtener_recuerdos()

        if recuerdos:

            resumen = "\n".join(
                f"- {clave}: {valor}"
                for clave, valor in recuerdos
            )

            self.historial.append({
                "role": "system",
                "content": (
                    "Estos son datos que el usuario pidió guardar:\n"
                    + resumen
                )
            })

        # Recuperar conversaciones
        self.historial.extend(obtener_historial())

    # ======================================
    # DETENER ASISTENTE
    # ======================================

    def stop(self):

        self.running = False

        self.status_changed.emit(
            "Deteniendo JARVIS..."
        )

    # ======================================
    # CONSULTAR OLLAMA Y HERRAMIENTAS
    # ======================================

    def consultar_ollama(self, texto):

        texto_limpio = texto.lower().strip()

        # Guardar nombre del proyecto
        prefijo = "recuerda que mi proyecto se llama "

        if texto_limpio.startswith(prefijo):

            proyecto = texto[len(prefijo):].strip()

            if proyecto:

                guardar_recuerdo("proyecto", proyecto)

                respuesta = (
                    f"Recordaré que tu proyecto se llama {proyecto}."
                )

                guardar_mensaje("user", texto)
                guardar_mensaje("assistant", respuesta)

                return respuesta

        # Consultar nombre del proyecto
        if any(frase in texto_limpio for frase in [
            "qué recuerdas de mi proyecto",
            "que recuerdas de mi proyecto",
            "cuál es mi proyecto",
            "cual es mi proyecto"
        ]):

            proyecto = buscar_recuerdo("proyecto")

            if proyecto:
                respuesta = f"Tu proyecto se llama {proyecto}."
            else:
                respuesta = (
                    "Todavía no tengo guardado el nombre de tu proyecto."
                )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta

        # Consultar hora
        if any(palabra in texto_limpio for palabra in [
            "qué hora es",
            "que hora es",
            "dime la hora",
            "hora actual"
        ]):

            respuesta = ejecutar_herramienta(
                "obtener_hora"
            )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta

        # Abrir calculadora
        if (
            "abre la calculadora" in texto_limpio
            or "abre calculadora" in texto_limpio
        ):

            respuesta = ejecutar_herramienta(
                "abrir_aplicacion",
                "calculadora"
            )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta

        # Abrir bloc de notas
        if (
            "abre el bloc de notas" in texto_limpio
            or "abre bloc de notas" in texto_limpio
        ):

            respuesta = ejecutar_herramienta(
                "abrir_aplicacion",
                "bloc de notas"
            )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta

        # Abrir Paint
        if (
            "abre paint" in texto_limpio
            or "abre el paint" in texto_limpio
        ):

            respuesta = ejecutar_herramienta(
                "abrir_aplicacion",
                "paint"
            )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta


        # Mostrar ventanas abiertas
        if any(frase in texto_limpio for frase in [
            "muestra las ventanas abiertas",
            "qué ventanas están abiertas",
            "que ventanas estan abiertas",
            "qué aplicaciones están abiertas",
            "que aplicaciones estan abiertas"
        ]):

            respuesta = ejecutar_herramienta(
                "listar_ventanas"
            )

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta


        # Buscar un botón en una ventana
        prefijo_buscar = "busca el boton "

        if texto_limpio.startswith(prefijo_buscar):

            instruccion = texto[len(prefijo_buscar):].strip()

            separador = " en "

            if separador in instruccion.lower():

                partes = instruccion.lower().split(separador, 1)

                nombre_boton = partes[0].strip()
                titulo_ventana = instruccion[len(partes[0]) + len(separador):].strip()

                if nombre_boton and titulo_ventana:

                    respuesta = ejecutar_herramienta(
                        "buscar_boton",
                        titulo_ventana,
                        nombre_boton
                    )

                else:
                    respuesta = "Dime el nombre del botón y la ventana."

            else:
                respuesta = "Indica el botón y la ventana donde debo buscarlo."

            guardar_mensaje("user", texto)
            guardar_mensaje("assistant", respuesta)

            return respuesta


        guardar_mensaje("user", texto)

        self.historial.append({
            "role": "user",
            "content": texto
        })

        # Limitar historial
        if len(self.historial) > 21:

            self.historial = (
                self.historial[:2] + self.historial[-19:]
            )

        # Preparar petición a Ollama
        payload = {
            "model": OLLAMA_MODEL,
            "messages": self.historial,
            "stream": False,
            "options": {
                "temperature": 0
            }
        }

        respuesta = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        respuesta.raise_for_status()

        contenido = (
            respuesta.json()["message"]["content"].strip()
        )

        # Guardar respuesta
        guardar_mensaje("assistant", contenido)

        self.historial.append({
            "role": "assistant",
            "content": contenido
        })

        return contenido

    # ======================================
    # MOTOR DE VOZ
    # ======================================

    def run(self):

        self.running = True

        pythoncom.CoInitialize()

        try:

            self.status_changed.emit(
                "Cargando modelo de voz..."
            )

            if not MODEL_PATH.exists():

                raise FileNotFoundError(
                    f"No se encontró el modelo: {MODEL_PATH}"
                )

            vosk.SetLogLevel(-1)

            model = vosk.Model(str(MODEL_PATH))

            recognizer = sr.Recognizer()

            recognizer.dynamic_energy_threshold = True
            recognizer.energy_threshold = 100

            with sr.Microphone(
                device_index=MICROPHONE_INDEX
            ) as microphone:

                self.status_changed.emit(
                    "Calibrando micrófono..."
                )

                recognizer.adjust_for_ambient_noise(
                    microphone,
                    duration=2
                )

                self.status_changed.emit(
                    "JARVIS está escuchando..."
                )

                while self.running:

                    try:

                        audio = recognizer.listen(
                            microphone,
                            timeout=1,
                            phrase_time_limit=12
                        )

                    except sr.WaitTimeoutError:
                        continue

                    datos = audio.get_raw_data(
                        convert_rate=16000,
                        convert_width=2
                    )

                    vosk_recognizer = vosk.KaldiRecognizer(
                        model,
                        16000
                    )

                    for inicio in range(0, len(datos), 4000):

                        bloque = datos[inicio:inicio + 4000]

                        vosk_recognizer.AcceptWaveform(
                            bloque
                        )

                    resultado = json.loads(
                        vosk_recognizer.FinalResult()
                    )

                    texto = resultado.get(
                        "text", ""
                    ).strip().lower()

                    if not texto:
                        continue


                    # Activación por voz
                    if "hola jarvis" in texto or texto == "jarvis":

                        self.esperando_comando = True

                        texto = texto.replace(
                            "hola jarvis", ""
                        ).strip()

                        if texto == "jarvis":
                            texto = ""

                        self.status_changed.emit(
                            "JARVIS activado. Te escucho..."
                        )

                        if not texto:
                            continue

                    elif not self.esperando_comando:
                        continue


                    self.text_recognized.emit(texto)

                    # Comando para salir
                    if texto in [
                        "salir",
                        "terminar",
                        "apagar jarvis"
                    ]:

                        self.response_ready.emit(
                            "Hasta luego. Cerrando sistemas."
                        )

                        break

                    self.status_changed.emit(
                        "Consultando inteligencia artificial..."
                    )

                    respuesta = self.consultar_ollama(
                        texto
                    )

                    self.response_ready.emit(
                        respuesta
                    )

                    # Síntesis de voz
                    voice = pyttsx3.init()

                    voice.setProperty(
                        "rate",
                        175
                    )

                    voice.say(respuesta)
                    voice.runAndWait()

                    voice.stop()
                    del voice

                    self.status_changed.emit(
                        "JARVIS está escuchando..."
                    )

        except Exception as error:

            self.error_occurred.emit(
                str(error)
            )

        finally:

            self.running = False

            self.status_changed.emit(
                "JARVIS detenido."
            )

            pythoncom.CoUninitialize()
