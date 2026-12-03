
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_PATH = BASE_DIR / "jarvis_memory.db"


def conectar():
    return sqlite3.connect(DATABASE_PATH)


def inicializar_memoria():
    with conectar() as conexion:
        cursor = conexion.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rol TEXT NOT NULL,
                mensaje TEXT NOT NULL,
                fecha DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS recuerdos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clave TEXT NOT NULL UNIQUE,
                valor TEXT NOT NULL,
                fecha DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conexion.commit()


def guardar_mensaje(rol, mensaje):
    with conectar() as conexion:
        conexion.execute(
            """
            INSERT INTO conversaciones (rol, mensaje)
            VALUES (?, ?)
            """,
            (rol, mensaje)
        )


def obtener_historial(limite=20):
    with conectar() as conexion:
        cursor = conexion.execute(
            """
            SELECT rol, mensaje
            FROM conversaciones
            ORDER BY id DESC
            LIMIT ?
            """,
            (limite,)
        )

        resultados = cursor.fetchall()

    return [
        {"role": rol, "content": mensaje}
        for rol, mensaje in reversed(resultados)
    ]


def guardar_recuerdo(clave, valor):
    with conectar() as conexion:
        conexion.execute(
            """
            INSERT INTO recuerdos (clave, valor)
            VALUES (?, ?)
            ON CONFLICT(clave)
            DO UPDATE SET
                valor = excluded.valor,
                fecha = CURRENT_TIMESTAMP
            """,
            (clave, valor)
        )


def obtener_recuerdos():
    with conectar() as conexion:
        cursor = conexion.execute(
            """
            SELECT clave, valor
            FROM recuerdos
            ORDER BY fecha DESC
            """
        )

        return cursor.fetchall()


def buscar_recuerdo(clave):
    with conectar() as conexion:
        cursor = conexion.execute(
            """
            SELECT valor
            FROM recuerdos
            WHERE clave = ?
            """,
            (clave,)
        )

        resultado = cursor.fetchone()

    return resultado[0] if resultado else None


def borrar_memoria():
    with conectar() as conexion:
        conexion.execute("DELETE FROM conversaciones")
        conexion.execute("DELETE FROM recuerdos")
