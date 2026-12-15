"""
Contador por dos líneas para la web.

Usa la clase `Boca` de reciclaje_dos_lineas.py SIN modificarla: aquí solo se
reproduce lo que hace el bucle de main() de ese script (asignar cada residuo a
la boca de su papelera, actualizar el estado y escribir el CSV), pero recibiendo
los fotogramas desde el navegador en vez de desde cv2.VideoCapture.
"""
import csv
import os
import threading
import uuid
from datetime import datetime
from time import monotonic

from reciclaje_dos_lineas import CLASES, CUBOS, RESIDUOS, Boca

ANCHO_PROCESO = 800   # el script original redimensiona a como mucho 800 px de ancho


def validar(separacion, umbral, mantener):
    if not 0 < mantener <= umbral <= 1 or separacion < 8:
        raise ValueError("Usa 0 < mantener <= umbral <= 1 y separacion >= 8.")


class SesionContador:
    def __init__(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        self.id = uuid.uuid4().hex[:12]
        self.lock = threading.Lock()
        self.inicio = monotonic()
        self.ruta = os.path.join(carpeta, f"registro_dos_lineas_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
        self.archivo = open(self.ruta, "w", newline="", encoding="utf-8-sig")
        self.csv = csv.writer(self.archivo, delimiter=";")
        self.csv.writerow(["segundo", "papelera", "evento", "clase", "correctos", "incorrectos", "total"])
        self.archivo.flush()
        self.lineas = []
        self.bocas = [Boca() for _ in CUBOS]
        self.ultimo = "Esperando residuos"

    # ------------------------------------------------------------ configuración
    def poner_lineas(self, puntos):
        """puntos: 6 puntos [x, y] en orden azul, amarilla, negra (2 por línea)."""
        if len(puntos) != 6:
            raise ValueError("Hacen falta 6 puntos (2 por papelera).")
        puntos = [(int(round(x)), int(round(y))) for x, y in puntos]
        lineas = [sorted(puntos[i:i + 2]) for i in range(0, 6, 2)]
        for a, b in lineas:
            if abs(b[0] - a[0]) < 15:
                raise ValueError("Los dos extremos de una línea están demasiado juntos en horizontal.")
        with self.lock:
            self.lineas = lineas
            self.bocas = [Boca() for _ in CUBOS]
            self.ultimo = "Esperando residuos"

    def reiniciar(self):
        """Igual que la tecla R del script: borra líneas y contadores y lo apunta en el CSV."""
        with self.lock:
            self.lineas = []
            self.bocas = [Boca() for _ in CUBOS]
            self.ultimo = "Esperando residuos"
            self.csv.writerow([f"{monotonic() - self.inicio:.2f}", "", "REINICIO", "", 0, 0, 0])
            self.archivo.flush()

    # ------------------------------------------------------------ un fotograma
    def procesar(self, detecciones, instante, separacion, umbral):
        """detecciones: lista de (x1, y1, x2, y2, class_id, conf) en píxeles del fotograma procesado."""
        lineas = self.lineas
        if len(lineas) < 3:
            return []
        muestras = [[] for _ in CUBOS]
        for x1, y1, x2, y2, indice, conf in detecciones:
            clase = CLASES.get(int(indice), f"ID {indice}")
            if clase not in RESIDUOS:
                continue
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            opciones = []
            for i, ((ax, ay), (bx, by)) in enumerate(lineas):
                if ax <= x <= bx:
                    d = y - ay - (by - ay) * (x - ax) / (bx - ax)
                    if -separacion - 75 <= d <= 55:
                        opciones.append((abs(x - (ax + bx) / 2), i, x - ax, d))
            if opciones:
                _, i, x_local, d = min(opciones)
                muestras[i].append((float(conf), clase, x_local, d))

        nuevos = []
        for i, boca in enumerate(self.bocas):
            nombre, correcta, _ = CUBOS[i]
            ancho_boca = lineas[i][1][0] - lineas[i][0][0]
            eventos = boca.actualizar(muestras[i], instante, separacion, umbral, ancho_boca)
            total = sum(boca.stock.values())
            aciertos = boca.stock[correcta]
            errores = total - aciertos
            for evento, clase in eventos:
                tipo = "correcto" if clase == correcta else "incorrecto"
                self.ultimo = f"{nombre}: {evento} / {clase} ({tipo})"
                segundo = f"{instante - self.inicio:.2f}"
                self.csv.writerow([segundo, nombre, evento, clase, aciertos, errores, total])
                nuevos.append({"segundo": segundo, "papelera": nombre, "evento": evento,
                               "clase": clase, "tipo": tipo})
            if eventos:
                self.archivo.flush()
        return nuevos

    def estado(self):
        filas = []
        for i, boca in enumerate(self.bocas):
            nombre, correcta, _ = CUBOS[i]
            total = sum(boca.stock.values())
            aciertos = boca.stock[correcta]
            filas.append({"nombre": nombre, "correcta": correcta, "correctos": aciertos,
                          "incorrectos": total - aciertos, "total": total,
                          "pendiente": boca.pendiente, "stock": dict(boca.stock)})
        return {"bocas": filas, "ultimo": self.ultimo, "lineas": self.lineas,
                "csv": os.path.basename(self.ruta)}
