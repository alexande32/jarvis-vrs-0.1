
import subprocess
import time

import pythoncom
import pyautogui

from pywinauto import Desktop


# ==========================================
# APLICACIONES PERMITIDAS
# ==========================================

APLICACIONES = {
    "calculadora": ["calc.exe"],
    "bloc de notas": ["notepad.exe"],
    "paint": ["mspaint.exe"],
}


# ==========================================
# ABRIR APLICACIONES
# ==========================================

def abrir_aplicacion(nombre):

    nombre = nombre.lower().strip()

    comando = APLICACIONES.get(nombre)

    if comando is None:
        return "Esa aplicación todavía no está en mi lista."

    try:
        subprocess.Popen(comando)
        time.sleep(1)

        return f"He abierto {nombre}."

    except OSError as error:
        return f"No pude abrir la aplicación: {error}"


# ==========================================
# IDENTIFICAR VENTANAS ABIERTAS
# ==========================================

def listar_ventanas():

    com_inicializado = False

    try:
        pythoncom.CoInitialize()
        com_inicializado = True

        ventanas = Desktop(backend="uia").windows()

        nombres = []

        for ventana in ventanas:

            titulo = ventana.window_text().strip()

            if titulo:
                nombres.append(titulo)

        if not nombres:
            return "No encontré ventanas abiertas."

        return "Ventanas abiertas: " + ", ".join(nombres[:15])

    except Exception as error:
        return f"No pude identificar las ventanas: {repr(error)}"

    finally:
        if com_inicializado:
            pythoncom.CoUninitialize()


# ==========================================
# ESCRIBIR TEXTO
# ==========================================

def escribir_texto(texto):

    try:
        pyautogui.write(
            texto,
            interval=0.03
        )

        return "Texto escrito correctamente."

    except Exception as error:
        return f"No pude escribir: {repr(error)}"


# ==========================================
# INSPECCIONAR CONTROLES DE UNA VENTANA
# ==========================================

def inspeccionar_ventana(titulo):

    com_inicializado = False

    try:
        pythoncom.CoInitialize()
        com_inicializado = True

        ventanas = Desktop(backend="uia").windows()

        ventana_objetivo = None

        for ventana in ventanas:

            nombre = ventana.window_text().strip()

            if titulo.lower() in nombre.lower():
                ventana_objetivo = ventana
                break

        if ventana_objetivo is None:
            return (
                f"No encontré una ventana con el título: {titulo}"
            )

        controles = ventana_objetivo.descendants()

        resultados = []

        for control in controles[:40]:

            tipo = control.element_info.control_type
            nombre = control.window_text().strip()

            if nombre or tipo:

                resultados.append(
                    f"Tipo: {tipo} | Nombre: {nombre}"
                )

        if not resultados:
            return "No encontré controles en esa ventana."

        return (
            f"Controles de {ventana_objetivo.window_text()}:\n"
            + "\n".join(resultados)
        )

    except Exception as error:

        return (
            f"No pude inspeccionar la ventana: {repr(error)}"
        )

    finally:

        if com_inicializado:
            pythoncom.CoUninitialize()

# ==========================================
# BUSCAR UN BOTÓN EN UNA VENTANA
# ==========================================

def buscar_boton(titulo_ventana, nombre_boton):

    com_inicializado = False

    try:
        pythoncom.CoInitialize()
        com_inicializado = True

        ventanas = Desktop(backend="uia").windows()

        ventana_objetivo = None

        for ventana in ventanas:

            titulo = ventana.window_text().strip()

            if titulo_ventana.lower() in titulo.lower():
                ventana_objetivo = ventana
                break

        if ventana_objetivo is None:
            return f"No encontré la ventana: {titulo_ventana}"

        botones = ventana_objetivo.descendants(
            control_type="Button"
        )

        encontrados = []

        for boton in botones:

            nombre = boton.window_text().strip()

            if nombre_boton.lower() in nombre.lower():

                encontrados.append(nombre)

        if not encontrados:
            return f"No encontré el botón: {nombre_boton}"

        return (
            f"Encontré {len(encontrados)} coincidencia(s): "
            + ", ".join(encontrados[:10])
        )

    except Exception as error:

        return f"Error al buscar el botón: {repr(error)}"

    finally:

        if com_inicializado:
            pythoncom.CoUninitialize()
