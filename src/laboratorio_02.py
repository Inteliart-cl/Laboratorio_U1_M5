"""Entrena XOR y compara tres redes en validación antes de abrir prueba."""

import argparse
import json
import os

import pandas as pd

from evidencias import RESULTADOS, curvas_png, matriz_png, metricas
from generar_dataset import ROOT, SEED
from laboratorio_01 import ENTRADAS_LOGICAS, XOR_REAL, entrenar_perceptron
from mlp import MLP
from preparar_datos import preparar_datos

CONFIGURACIONES = {"A": ((16, 8), .01), "B": ((16, 8), .1), "C": ((32, 16), .01)}
EPOCAS = 50
LOTE = 32
UMBRAL = .5


class MLPKeras:
    """Implementación alternativa con Keras 3 y backend PyTorch."""

    def __init__(self, capas, tasa):
        os.environ["KERAS_BACKEND"] = "torch"
        import keras

        keras.utils.set_random_seed(SEED)
        self.modelo = keras.Sequential([
            keras.Input(shape=(capas[0],)),
            *(keras.layers.Dense(n, activation="relu") for n in capas[1:-1]),
            keras.layers.Dense(capas[-1], activation="sigmoid"),
        ])
        inicial = MLP(capas, tasa)
        self.modelo.set_weights([p for par in zip(inicial.pesos, inicial.sesgos) for p in par])
        self.modelo.compile(
            optimizer=keras.optimizers.SGD(learning_rate=tasa),
            loss="binary_crossentropy", metrics=["accuracy"],
        )

    def fit(self, xtr, ytr, xv, yv, epochs, batch_size):
        return self.modelo.fit(xtr, ytr, validation_data=(xv, yv), epochs=epochs,
                               batch_size=batch_size, verbose=0).history

    def predecir_proba(self, x):
        return self.modelo.predict(x, verbose=0).ravel()

    def guardar(self, ruta):
        self.modelo.save(ruta)


def ejecutar(backend):
    salida = RESULTADOS / "laboratorio_02"
    carpeta_modelos = ROOT / "models"
    if backend == "keras":
        salida = salida / "keras"
        carpeta_modelos = carpeta_modelos / "keras"
    salida.mkdir(parents=True, exist_ok=True)
    carpeta_modelos.mkdir(parents=True, exist_ok=True)
    red = MLP if backend == "numpy" else MLPKeras

    # XOR es una tabla de verdad de cuatro filas. Aquí se verifica su ajuste completo.
    red_xor = red((2, 8, 1), .1)
    red_xor.fit(ENTRADAS_LOGICAS, XOR_REAL, ENTRADAS_LOGICAS, XOR_REAL, epochs=500, batch_size=4)
    p_xor = red_xor.predecir_proba(ENTRADAS_LOGICAS)
    casos = pd.DataFrame(ENTRADAS_LOGICAS, columns=["x1", "x2"])
    casos = casos.assign(XOR_real=XOR_REAL, probabilidad=p_xor, XOR_pred=(p_xor >= UMBRAL).astype(int))
    casos.to_csv(salida / "xor_mlp.csv", index=False)

    datos = preparar_datos()
    xtr, ytr = datos.obtener(datos.entrenamiento)
    xv, yv = datos.obtener(datos.validacion)
    base = entrenar_perceptron(xtr, ytr)
    base_validacion = metricas("Perceptrón", yv, base.predict(xv))
    resultados = [base_validacion]
    historiales = {}
    modelos = {}
    for nombre, (ocultas, tasa) in CONFIGURACIONES.items():
        modelo = red((xtr.shape[1], *ocultas, 1), tasa)
        hist = modelo.fit(xtr, ytr, xv, yv, epochs=EPOCAS, batch_size=LOTE)
        pred = (modelo.predecir_proba(xv) >= UMBRAL).astype(int)
        resultados.append(metricas(nombre, yv, pred))
        historiales[nombre] = hist
        modelos[nombre] = modelo
        pd.DataFrame(hist).assign(epoca=range(1, EPOCAS + 1)).to_csv(
            salida / f"historial_{nombre}.csv", index=False
        )

    validacion = pd.DataFrame(resultados)
    validacion.to_csv(salida / "comparacion_validacion.csv", index=False)
    mejor = max(resultados[1:], key=lambda fila: fila["f1"])
    nombre = mejor["modelo"]
    modelo = modelos[nombre]
    decision = {"modelo": nombre, "criterio": "F1 de validación", "f1_validacion": mejor["f1"],
                "umbral": UMBRAL, "semilla": SEED, "epocas": EPOCAS, "lote": LOTE, "backend": backend}
    (salida / "seleccion.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    curvas_png(salida / "curvas_perdida_validacion.png", historiales)
    matriz_png(salida / "matrices_validacion.png", [("Perceptrón", base_validacion), (f"MLP {nombre}", mejor)])

    # La selección se fijó antes de transformar y evaluar el conjunto de prueba.
    xt, yt = datos.obtener(datos.prueba)
    base_prueba = metricas("Perceptrón", yt, base.predict(xt))
    mlp_prueba = metricas(nombre, yt, (modelo.predecir_proba(xt) >= UMBRAL).astype(int))
    prueba = pd.DataFrame([base_prueba, mlp_prueba])
    prueba.to_csv(salida / "comparacion_prueba.csv", index=False)
    matriz_png(salida / "matrices_prueba.png", [("Perceptrón", base_prueba), (f"MLP {nombre}", mlp_prueba)])
    extension = ".npz" if backend == "numpy" else ".keras"
    modelo.guardar(carpeta_modelos / f"mlp_seleccionado{extension}")
    escalador = pd.DataFrame({"predictor": datos.variables, "media": datos.escalador.mean_,
                             "escala": datos.escalador.scale_})
    escalador.to_csv(carpeta_modelos / "escalador.csv", index=False)

    print(casos.to_string(index=False))
    print(f"\nValidación. MLP seleccionado: {nombre}")
    print(validacion.to_string(index=False))
    print("\nPrueba final")
    print(prueba.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "keras"), default="numpy")
    ejecutar(parser.parse_args().backend)
