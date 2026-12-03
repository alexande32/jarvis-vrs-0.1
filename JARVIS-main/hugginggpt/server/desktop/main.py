
import sys

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
)
from PySide6.QtCore import Qt

from desktop.core.assistant import JarvisAssistant


class JarvisWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("JARVIS Desktop")
        self.resize(1000, 650)

        self.assistant = None

        self.setStyleSheet("""
            QMainWindow {
                background-color: #101820;
            }

            QLabel {
                color: #00d9ff;
                font-size: 18px;
            }

            QTextEdit {
                background-color: #17232e;
                color: white;
                border: 1px solid #00aacc;
                border-radius: 10px;
                padding: 12px;
                font-size: 14px;
            }

            QPushButton {
                background-color: #007f99;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 22px;
                font-size: 14px;
            }

            QPushButton:hover {
                background-color: #00aacc;
            }

            QPushButton:disabled {
                background-color: #45545c;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(25, 25, 25, 25)
        layout.setSpacing(18)

        titulo = QLabel("J.A.R.V.I.S")
        titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        titulo.setStyleSheet(
            "font-size: 36px; font-weight: bold;"
        )

        self.estado = QLabel("● SISTEMA DESCONECTADO")
        self.estado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.estado.setStyleSheet("color: #ff5555;")

        self.conversacion = QTextEdit()
        self.conversacion.setReadOnly(True)
        self.conversacion.setPlaceholderText(
            "Aquí aparecerá la conversación con JARVIS..."
        )

        botones = QHBoxLayout()

        self.btn_detener = QPushButton("DETENER JARVIS")
        self.btn_reiniciar = QPushButton("REINICIAR JARVIS")

        self.btn_detener.clicked.connect(self.detener)

        botones.addWidget(self.btn_detener)

        layout.addWidget(titulo)
        layout.addWidget(self.estado)
        layout.addWidget(self.conversacion)
        layout.addLayout(botones)

        self.conversacion.append(
            "JARVIS: Interfaz gráfica inicializada."
        )
        self.iniciar()

    def iniciar(self):

        if self.assistant and self.assistant.isRunning():
            return

        self.assistant = JarvisAssistant()

        self.assistant.status_changed.connect(
            self.actualizar_estado
        )

        self.assistant.text_recognized.connect(
            self.mostrar_usuario
        )

        self.assistant.response_ready.connect(
            self.mostrar_jarvis
        )

        self.assistant.error_occurred.connect(
            self.mostrar_error
        )

        self.assistant.finished.connect(
            self.finalizado
        )

        self.estado.setText("● INICIANDO JARVIS...")
        self.estado.setStyleSheet("color: #ffaa00;")

        self.conversacion.append(
            "JARVIS: Iniciando motor de voz..."
        )

        self.assistant.start()

    def detener(self):

        if self.assistant and self.assistant.isRunning():
            self.assistant.stop()
            self.btn_detener.setEnabled(False)

    def actualizar_estado(self, mensaje):

        self.estado.setText("● " + mensaje)

        if "escuchando" in mensaje.lower():
            self.estado.setStyleSheet("color: #00dd88;")
        elif "error" in mensaje.lower():
            self.estado.setStyleSheet("color: #ff5555;")
        else:
            self.estado.setStyleSheet("color: #ffaa00;")

    def mostrar_usuario(self, texto):
        self.conversacion.append("TÚ: " + texto)

    def mostrar_jarvis(self, texto):
        self.conversacion.append("JARVIS: " + texto)

    def mostrar_error(self, error):
        self.conversacion.append("ERROR: " + error)
        self.estado.setStyleSheet("color: #ff5555;")

    def finalizado(self):
        self.btn_detener.setEnabled(True)

    def closeEvent(self, event):

        if self.assistant and self.assistant.isRunning():
            self.assistant.stop()
            self.assistant.wait(3000)

        event.accept()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    ventana = JarvisWindow()
    ventana.show()

    sys.exit(app.exec())
