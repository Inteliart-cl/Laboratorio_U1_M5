"""Genera la base sintética de reemplazo para ambos laboratorios."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "clientes_sinteticos.csv"
SEED = 42
N_CLIENTES = 3000
N_ABANDONOS = 1269


def generar_dataset():
    rng = np.random.default_rng(SEED)
    n = N_CLIENTES
    clientes = pd.DataFrame({
        "antiguedad_meses": rng.integers(1, 73, size=n),
        "cargo_mensual_clp": rng.integers(100, 651, size=n) * 100,
        "uso_mensual_horas": rng.uniform(2, 82, size=n).round(1),
        "tickets_90d": rng.integers(0, 7, size=n),
        "satisfaccion_0_10": rng.uniform(0, 10, size=n).round(1),
        "meses_mora_12m": rng.choice([0, 1, 2, 3], n, p=[.55, .25, .14, .06]),
        "descuento_pct": rng.choice([0, 5, 10, 15, 20], n),
        "reajuste_reciente": rng.binomial(1, .42, size=n),
    })

    insatisfaccion = (5 - clientes["satisfaccion_0_10"]) / 2.5
    tickets = (clientes["tickets_90d"] - 3) / 2
    cargo = (clientes["cargo_mensual_clp"] - 37500) / 15000
    uso_bajo = np.maximum(0, (42 - clientes["uso_mensual_horas"]) / 20)
    baja_satisfaccion = np.maximum(0, insatisfaccion)
    riesgo = (
        .50 * insatisfaccion + .30 * tickets + .35 * cargo
        + .26 * clientes["meses_mora_12m"]
        - .25 * (clientes["antiguedad_meses"] - 36) / 20
        - .18 * (clientes["descuento_pct"] - 10) / 5
        + .35 * uso_bajo + .20 * clientes["reajuste_reciente"]
        + 1.70 * baja_satisfaccion * np.maximum(0, tickets)
        + 2.05 * clientes["reajuste_reciente"] * uso_bajo
        + .85 * np.abs((clientes["uso_mensual_horas"] - 42) / 20) ** 2
        + rng.logistic(0, .42, n)
    )
    # Igualamos solo el conteo de clases informado por el manual.
    indices_abandono = np.argsort(riesgo.to_numpy())[-N_ABANDONOS:]
    clientes["abandono"] = 0
    clientes.loc[indices_abandono, "abandono"] = 1
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    clientes.to_csv(DATASET, index=False)
    return clientes


if __name__ == "__main__":
    base = generar_dataset()
    print(base.head().to_string(index=False))
    print(base["abandono"].value_counts().sort_index().to_string())
