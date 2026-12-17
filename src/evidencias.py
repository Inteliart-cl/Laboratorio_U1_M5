"""Cálculo y visualización de evidencias que utilizan ambos laboratorios."""

from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from generar_dataset import ROOT

RESULTADOS = ROOT / "resultados"
TINTA = "#14263C"
AZUL = "#245AA4"
NARANJA = "#B7531C"


def metricas(nombre, real, pred):
    tn, fp, fn, tp = confusion_matrix(real, pred, labels=[0, 1]).ravel()
    return {
        "modelo": nombre,
        "accuracy": accuracy_score(real, pred),
        "precision": precision_score(real, pred, zero_division=0),
        "recall": recall_score(real, pred, zero_division=0),
        "f1": f1_score(real, pred, zero_division=0),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def fuente(tamano):
    for nombre in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue
    return ImageFont.load_default(size=tamano)


def matriz_png(ruta, paneles):
    ancho = 390
    figura = Image.new("RGB", (ancho * len(paneles), 325), "white")
    dib = ImageDraw.Draw(figura)
    for i, (titulo, m) in enumerate(paneles):
        cx = ancho * i + ancho // 2
        dib.text((cx, 23), titulo, font=fuente(22), fill=TINTA, anchor="mm")
        for columna, clase in enumerate(("Pred. 0", "Pred. 1")):
            dib.text((cx + (columna - .5) * 94 + 25, 61), clase,
                     font=fuente(18), fill=TINTA, anchor="mm")
        valores = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]
        etiquetas = [["VN", "FP"], ["FN", "VP"]]
        for fila in range(2):
            y = 81 + 94 * fila
            dib.text((cx - 127, y + 47), f"Real {fila}", font=fuente(18), fill=TINTA, anchor="mm")
            for columna in range(2):
                x = cx - 69 + 94 * columna
                color = "#E6EFFA" if fila == columna else "#FFF0E4"
                dib.rectangle((x, y, x + 94, y + 94), fill=color, outline="white", width=3)
                dib.text((x + 47, y + 32), str(valores[fila][columna]),
                         font=fuente(31), fill=TINTA, anchor="mm")
                dib.text((x + 47, y + 66), etiquetas[fila][columna],
                         font=fuente(17), fill=TINTA, anchor="mm")
    figura.save(ruta)


def curvas_png(ruta, historiales):
    ancho = 420
    figura = Image.new("RGB", (ancho * len(historiales), 350), "white")
    dib = ImageDraw.Draw(figura)
    series = (("loss", AZUL, "Entrenamiento"), ("val_loss", NARANJA, "Validación"))
    filas = [valor for h in historiales.values() for clave, _, _ in series for valor in h[clave]]
    # Escala compartida para que las tres configuraciones se puedan comparar visualmente.
    minimo = max(0, int(min(filas) * 10 - .2) / 10)
    maximo = (int(max(filas) * 10) + 1) / 10
    for i, (nombre, historial) in enumerate(historiales.items()):
        izq, der = i * ancho + 56, (i + 1) * ancho - 15
        arriba, abajo = 58, 273
        dib.text(((izq + der) / 2, 24), f"Modelo {nombre}", font=fuente(23), fill=TINTA, anchor="mm")
        for paso in range(5):
            valor = minimo + (maximo - minimo) * paso / 4
            y = abajo - paso * (abajo - arriba) / 4
            dib.line((izq, y, der, y), fill="#DDE4ED")
            dib.text((izq - 7, y), f"{valor:.2f}".replace(".", ","),
                     font=fuente(16), fill=TINTA, anchor="rm")
        dib.line((izq, arriba, izq, abajo, der, abajo), fill=TINTA, width=2)
        n = len(historial["loss"])
        for epoca in (1, 10, 20, 30, 40, n):
            x = izq + (epoca - 1) * (der - izq) / (n - 1)
            dib.text((x, abajo + 18), str(epoca), font=fuente(17), fill=TINTA, anchor="mm")
        dib.text(((izq + der) / 2, abajo + 43), "Época", font=fuente(16), fill=TINTA, anchor="mm")
        for clave, color, _ in series:
            puntos = [
                (izq + k * (der - izq) / (n - 1), abajo - (v - minimo) * (abajo - arriba) / (maximo - minimo))
                for k, v in enumerate(historial[clave])
            ]
            dib.line(puntos, fill=color, width=4)
    centro = figura.width // 2
    for posicion, (_, color, etiqueta) in zip((centro - 163, centro + 22), series):
        dib.line((posicion, 338, posicion + 26, 338), fill=color, width=4)
        dib.text((posicion + 33, 338), etiqueta, font=fuente(18), fill=TINTA, anchor="lm")
    figura.save(ruta)
