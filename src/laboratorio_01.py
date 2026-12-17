"""Neurona manual, AND/XOR y línea base de abandono."""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron

from evidencias import RESULTADOS, matriz_png, metricas
from generar_dataset import SEED
from preparar_datos import preparar_datos

ENTRADAS_LOGICAS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
AND_REAL = np.array([0, 0, 0, 1])
XOR_REAL = np.array([0, 1, 1, 0])
ETA_BASE = .01
ITERACIONES_BASE = 100


def entrenar_perceptron(x, y, eta=ETA_BASE, iteraciones=ITERACIONES_BASE):
    return Perceptron(eta0=eta, max_iter=iteraciones, tol=None, random_state=SEED).fit(x, y)


def ejecutar(eta=ETA_BASE, iteraciones=ITERACIONES_BASE):
    salida = RESULTADOS / "laboratorio_01"
    salida.mkdir(parents=True, exist_ok=True)
    datos = preparar_datos()
    xtr, ytr = datos.obtener(datos.entrenamiento)
    xv, yv = datos.obtener(datos.validacion)

    z = np.array([.8, .6]) @ np.array([1.2, .8]) - 1
    pd.DataFrame([{"z": z, "clase": int(z >= 0)}]).to_csv(salida / "neurona_manual.csv", index=False)
    and_pred = entrenar_perceptron(ENTRADAS_LOGICAS, AND_REAL).predict(ENTRADAS_LOGICAS)
    xor_pred = entrenar_perceptron(ENTRADAS_LOGICAS, XOR_REAL).predict(ENTRADAS_LOGICAS)
    logica = pd.DataFrame(ENTRADAS_LOGICAS, columns=["x1", "x2"])
    logica = logica.assign(AND_real=AND_REAL, AND_pred=and_pred, XOR_real=XOR_REAL, XOR_pred=xor_pred)
    logica.to_csv(salida / "and_xor_perceptron.csv", index=False)

    variantes = [
        ("Perceptrón base", ETA_BASE, ITERACIONES_BASE),
        ("Menos iteraciones", ETA_BASE, 20),
        ("Mayor eta", .1, ITERACIONES_BASE),
    ]
    if (eta, iteraciones) not in {(tasa, pasos) for _, tasa, pasos in variantes}:
        variantes.append(("Configuración CLI", eta, iteraciones))

    resultados = []
    pred_base = None
    for nombre, tasa, pasos in variantes:
        pred = entrenar_perceptron(xtr, ytr, tasa, pasos).predict(xv)
        if pred_base is None:
            pred_base = pred
        fila = metricas(nombre, yv, pred)
        fila.update(eta=tasa, iteraciones=pasos, cambios_vs_base=int(np.count_nonzero(pred != pred_base)))
        resultados.append(fila)
    resumen = pd.DataFrame(resultados)
    resumen.to_csv(salida / "perceptron_validacion.csv", index=False)
    matriz_png(salida / "matriz_perceptron_validacion.png", [("Perceptrón base", resultados[0])])

    filas = []
    for nombre in ("entrenamiento", "validacion", "prueba"):
        indices = getattr(datos, nombre)
        positivos = int(datos.objetivo[indices].sum())
        filas.append({"particion": nombre, "total": len(indices), "abandono_0": len(indices) - positivos,
                      "abandono_1": positivos})
    pd.DataFrame(filas).to_csv(salida / "particiones.csv", index=False)
    print(f"Neurona manual: z={z:.2f}, clase={int(z >= 0)}")
    print(logica.to_string(index=False))
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eta", type=float, default=ETA_BASE)
    parser.add_argument("--iteraciones", type=int, default=ITERACIONES_BASE)
    args = parser.parse_args()
    ejecutar(args.eta, args.iteraciones)
