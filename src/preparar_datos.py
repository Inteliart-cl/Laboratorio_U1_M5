"""Partición estratificada y escalamiento ajustado solo en entrenamiento."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from generar_dataset import DATASET, SEED


@dataclass
class Particiones:
    variables: list[str]
    objetivo: np.ndarray
    entrenamiento: np.ndarray
    validacion: np.ndarray
    prueba: np.ndarray
    escalador: StandardScaler
    x: pd.DataFrame

    def obtener(self, indices):
        return self.escalador.transform(self.x.iloc[indices]), self.objetivo[indices]


def preparar_datos():
    base = pd.read_csv(DATASET)
    x = base.drop(columns="abandono")
    y = base["abandono"].to_numpy()
    entrenamiento, resto = train_test_split(
        np.arange(len(base)), test_size=.4, stratify=y, random_state=SEED
    )
    validacion, prueba = train_test_split(
        resto, test_size=.5, stratify=y[resto], random_state=SEED
    )
    return Particiones(
        x.columns.tolist(), y, entrenamiento, validacion, prueba,
        StandardScaler().fit(x.iloc[entrenamiento]), x
    )
