
from datetime import datetime

from desktop.tools.app_control import (
    abrir_aplicacion,
    listar_ventanas,
    escribir_texto
)
from desktop.tools.app_control import (
    abrir_aplicacion,
    listar_ventanas,
    escribir_texto,
    inspeccionar_ventana
)

# ==========================================
# FECHA Y HORA
# ==========================================

def obtener_hora():

    ahora = datetime.now()

    return ahora.strftime(
        "Hoy es %d/%m/%Y y son las %H:%M:%S."
    )


# ==========================================
# REGISTRO DE HERRAMIENTAS
# ==========================================

HERRAMIENTAS = {

    "obtener_hora": obtener_hora,

    "abrir_aplicacion": abrir_aplicacion,

    "listar_ventanas": listar_ventanas,

    "escribir_texto": escribir_texto,

    "inspeccionar_ventana": inspeccionar_ventana

}

# ==========================================
# EJECUTOR DE HERRAMIENTAS
# ==========================================

def ejecutar_herramienta(nombre, *args):

    herramienta = HERRAMIENTAS.get(nombre)

    if herramienta is None:

        return "No conozco esa herramienta."

    try:

        return herramienta(*args)

    except Exception as error:

        return f"Error al ejecutar la herramienta: {error}"
