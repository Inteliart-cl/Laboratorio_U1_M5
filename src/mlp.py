"""MLP didáctico con ReLU, sigmoide y SGD por minilotes."""

import numpy as np

from generar_dataset import SEED


def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class MLP:
    def __init__(self, capas, tasa):
        self.rng = np.random.default_rng(SEED)
        self.tasa = tasa
        self.pesos = []
        self.sesgos = []
        for entrada, salida in zip(capas[:-1], capas[1:]):
            limite = np.sqrt(6 / (entrada + salida))
            self.pesos.append(self.rng.uniform(-limite, limite, (entrada, salida)))
            self.sesgos.append(np.zeros(salida))

    def _forward(self, x):
        activaciones = [x]
        logits = []
        for i, (pesos, sesgos) in enumerate(zip(self.pesos, self.sesgos)):
            z = activaciones[-1] @ pesos + sesgos
            logits.append(z)
            activaciones.append(sigmoide(z) if i == len(self.pesos) - 1 else np.maximum(z, 0))
        return activaciones, logits

    def _actualizar(self, x, y):
        a, z = self._forward(x)
        # Derivada de BCE respecto del logit de la salida sigmoide.
        delta = (a[-1] - y.reshape(-1, 1)) / len(y)
        for i in range(len(self.pesos) - 1, -1, -1):
            delta_anterior = None
            if i > 0:
                delta_anterior = (delta @ self.pesos[i].T) * (z[i - 1] > 0)
            self.pesos[i] -= self.tasa * (a[i].T @ delta)
            self.sesgos[i] -= self.tasa * delta.sum(axis=0)
            delta = delta_anterior

    def _medir(self, x, y):
        a, z = self._forward(x)
        logits = z[-1].ravel()
        perdida = np.mean(np.logaddexp(0, logits) - y * logits)
        aciertos = np.mean((a[-1].ravel() >= .5) == y)
        return float(perdida), float(aciertos)

    def fit(self, xtr, ytr, xv, yv, epochs, batch_size):
        historial = {clave: [] for clave in ("loss", "accuracy", "val_loss", "val_accuracy")}
        for _ in range(epochs):
            orden = self.rng.permutation(len(ytr))
            for inicio in range(0, len(orden), batch_size):
                lote = orden[inicio:inicio + batch_size]
                self._actualizar(xtr[lote], ytr[lote])
            loss, accuracy = self._medir(xtr, ytr)
            val_loss, val_accuracy = self._medir(xv, yv)
            for clave, valor in zip(historial, (loss, accuracy, val_loss, val_accuracy)):
                historial[clave].append(valor)
        return historial

    def predecir_proba(self, x):
        return self._forward(x)[0][-1].ravel()

    def guardar(self, ruta):
        parametros = {}
        for i, (pesos, sesgos) in enumerate(zip(self.pesos, self.sesgos)):
            parametros[f"w{i}"] = pesos
            parametros[f"b{i}"] = sesgos
        np.savez(ruta, **parametros)
