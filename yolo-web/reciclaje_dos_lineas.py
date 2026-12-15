"""Contador local por dos cruces, con registro CSV."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2
from PIL import Image
from rfdetr import RFDETRNano

CLASES = {1: "envases", 2: "papel", 3: "papelera_amarilla",
          4: "papelera_azul", 5: "papelera_negra", 6: "resto"}
CUBOS = (("Azul", "papel", (255, 180, 60)),
         ("Amarilla", "envases", (50, 225, 255)),
         ("Negra", "resto", (240, 240, 240)))
RESIDUOS = {"papel", "envases", "resto"}


class Boca:
    def __init__(self):
        self.stock = Counter()
        self.reiniciar_trayectoria()

    def reiniciar_trayectoria(self):
        self.ultimo = None
        self.votos = Counter()
        self.pendiente = None
        self.desde = 0

    def actualizar(self, muestras, t, separacion, umbral, ancho):
        eventos = []
        if self.pendiente and t - self.desde > 4:
            eventos.append(("CANCELADO: tiempo agotado", self.votos.most_common(1)[0][0]))
            self.reiniciar_trayectoria()

        if self.ultimo and t - self.ultimo[2] > 0.8:
            if self.pendiente:
                eventos.append(("CANCELADO: deteccion perdida", self.votos.most_common(1)[0][0]))
            self.reiniciar_trayectoria()

        anterior = self.ultimo
        if anterior:
            xa, da, _ = anterior
            muestras = [m for m in muestras if (m[2] - xa)**2 + (m[3] - da)**2 <= 120**2
                        and (m[0] >= umbral or m[1] in self.votos)]
            clave = lambda m: (m[2] - xa)**2 + (m[3] - da)**2
        else:
            muestras = [m for m in muestras if m[0] >= umbral]
            clave = lambda m: -m[0]

        if not muestras:
            return eventos
        confianza, clase, x, d = min(muestras, key=clave)
        self.votos[clase] += confianza
        self.ultimo = (x, d, t)
        tipo = self.votos.most_common(1)[0][0]
        if anterior is None or d == da:
            return eventos

        # Interpolar el punto de cruce para limitarlo al ancho de la boca.
        limites = (-separacion, 0) if d > da else (0, -separacion)
        for limite in limites:
            cruza = da < limite <= d if d > da else d <= limite < da
            if not cruza:
                continue
            x_cruce = xa + (x - xa) * (limite - da) / (d - da)
            if not 0 <= x_cruce <= ancho:
                continue

            if d > da and limite == -separacion:
                if self.pendiente == "salida":
                    self.pendiente = None
                    eventos.append(("SALIDA CANCELADA", tipo))
                elif self.pendiente is None:
                    self.pendiente, self.desde = "entrada", t
                    eventos.append(("PENDIENTE ENTRADA", tipo))
            elif d > da and self.pendiente == "entrada":
                self.stock[tipo] += 1
                self.pendiente = None
                eventos.append(("ENTRADA", tipo))
            elif d < da and limite == 0:
                if self.pendiente is None and self.stock[tipo] > 0:
                    self.pendiente, self.desde = "salida", t
                    eventos.append(("PENDIENTE SALIDA", tipo))
            elif d < da and self.pendiente == "entrada":
                self.pendiente = None
                eventos.append(("ENTRADA CANCELADA", tipo))
            elif d < da and self.pendiente == "salida":
                if self.stock[tipo] > 0:
                    self.stock[tipo] -= 1
                    eventos.append(("SALIDA", tipo))
                else:
                    eventos.append(("SALIDA SIN STOCK", tipo))
                self.pendiente = None
        return eventos


def abrir(indice):
    for metodo in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        camara = cv2.VideoCapture(indice, metodo)
        ok, cuadro = camara.read()
        if ok:
            return camara, cuadro
        camara.release()
    raise SystemExit(f"No se pudo abrir la camara {indice}.")


def texto(cuadro, cadena, x, y, color=(255, 255, 255)):
    cv2.putText(cuadro, cadena, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--separacion", type=int, default=30)
    parser.add_argument("--umbral", type=float, default=.50)
    parser.add_argument("--mantener", type=float, default=.35)
    args = parser.parse_args()
    if not 0 < args.mantener <= args.umbral <= 1 or args.separacion < 8:
        parser.error("Usa 0 < mantener <= umbral <= 1 y separacion >= 8.")

    pesos = Path(__file__).with_name("weights.pt")
    if not pesos.is_file():
        raise SystemExit("Coloca weights.pt junto a reciclaje_dos_lineas.py.")
    camara, cuadro = abrir(args.camara)
    ventana = "Reciclaje - dos lineas"
    puntos = []
    bocas = [Boca() for _ in CUBOS]
    ultimo = "Esperando residuos"
    inicio = monotonic()
    nombre_registro = f"registro_dos_lineas_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"

    def marcar(evento, x, y, *_):
        if evento != cv2.EVENT_LBUTTONDOWN or len(puntos) >= 6:
            return
        if len(puntos) % 2 and abs(x - puntos[-1][0]) < 15:
            return
        puntos.append((x, y))

    try:
        cv2.namedWindow(ventana)
        cv2.setMouseCallback(ventana, marcar)
        cv2.imshow(ventana, cuadro)
        cv2.waitKey(1)
        modelo = RFDETRNano(pretrain_weights=str(pesos), device="cpu", num_classes=6)
        print(f"Registro: {Path(nombre_registro).resolve()}", flush=True)

        with open(nombre_registro, "w", newline="", encoding="utf-8-sig") as registro:
            eventos_csv = csv.writer(registro, delimiter=";")
            eventos_csv.writerow(["segundo", "papelera", "evento", "clase",
                                  "correctos", "incorrectos", "total"])
            while True:
                ok, cuadro = camara.read()
                instante = monotonic()
                if not ok:
                    break
                ancho = min(cuadro.shape[1], 800)
                alto = round(cuadro.shape[0] * ancho / cuadro.shape[1])
                cuadro = cv2.resize(cuadro, (ancho, alto))
                lineas = [sorted(puntos[i:i + 2]) for i in range(0, len(puntos) - 1, 2)]

                if len(lineas) < 3:
                    filas = [f"Marca los dos extremos de la linea gruesa: {CUBOS[len(lineas)][0]}",
                             "Orden: azul, amarilla, negra | R: reiniciar | Q: salir"]
                else:
                    foto = Image.fromarray(cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB))
                    detecciones = modelo.predict(foto, threshold=args.mantener)
                    muestras = [[] for _ in CUBOS]
                    for caja, indice, conf in zip(detecciones.xyxy, detecciones.class_id,
                                                   detecciones.confidence):
                        clase = CLASES.get(int(indice), f"ID {indice}")
                        x1, y1, x2, y2 = map(int, caja)
                        if conf >= args.umbral:
                            cv2.rectangle(cuadro, (x1, y1), (x2, y2), (60, 255, 60), 2)
                            texto(cuadro, f"{clase} {conf:.0%}", x1, max(16, y1 - 4), (60, 255, 60))
                        if clase not in RESIDUOS:
                            continue
                        x, y = (x1 + x2) / 2, (y1 + y2) / 2
                        opciones = []
                        for i, ((ax, ay), (bx, by)) in enumerate(lineas):
                            if ax <= x <= bx:
                                d = y - ay - (by - ay) * (x - ax) / (bx - ax)
                                if -args.separacion - 75 <= d <= 55:
                                    opciones.append((abs(x - (ax + bx) / 2), i, x - ax, d))
                        if opciones:
                            _, i, x_local, d = min(opciones)
                            muestras[i].append((float(conf), clase, x_local, d))

                    filas = []
                    for i, boca in enumerate(bocas):
                        nombre, correcta, _ = CUBOS[i]
                        ancho_boca = lineas[i][1][0] - lineas[i][0][0]
                        eventos = boca.actualizar(muestras[i], instante, args.separacion,
                                                  args.umbral, ancho_boca)
                        total = sum(boca.stock.values())
                        aciertos = boca.stock[correcta]
                        errores = total - aciertos
                        estado = f" | PENDIENTE {boca.pendiente}" if boca.pendiente else ""
                        filas.append(f"{nombre}: correctos {aciertos} | incorrectos {errores} | total {total}{estado}")
                        for evento, clase in eventos:
                            tipo = "correcto" if clase == correcta else "incorrecto"
                            ultimo = f"{nombre}: {evento} / {clase} ({tipo})"
                            eventos_csv.writerow([f"{instante-inicio:.2f}", nombre, evento,
                                                  clase, aciertos, errores, total])
                        if eventos:
                            registro.flush()
                    filas.append(f"Ultimo evento: {ultimo}")

                for i, (a, b) in enumerate(lineas):
                    color = CUBOS[i][2]
                    cv2.line(cuadro, a, b, color, 4)
                    cv2.line(cuadro, (a[0], a[1] - args.separacion),
                             (b[0], b[1] - args.separacion), color, 1)
                cv2.rectangle(cuadro, (0, 0), (ancho, 8 + 22 * len(filas)), (0, 0, 0), -1)
                for i, fila in enumerate(filas):
                    texto(cuadro, fila, 8, 21 + i * 22)
                cv2.imshow(ventana, cuadro)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord("q") or cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if tecla == ord("r"):
                    puntos.clear()
                    bocas = [Boca() for _ in CUBOS]
                    ultimo = "Esperando residuos"
                    eventos_csv.writerow([f"{monotonic()-inicio:.2f}", "", "REINICIO", "", 0, 0, 0])
                    registro.flush()
    finally:
        camara.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
