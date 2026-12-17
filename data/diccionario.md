# Diccionario de datos

La base recrea un caso ficticio de abandono. Cada fila representa un cliente sintético antes de la observación hipotética del abandono. La fila del CSV no es un predictor.

| Columna | Tipo y valores | Significado |
|---|---|---|
| `antiguedad_meses` | Entero, 1–72 | Meses como cliente |
| `cargo_mensual_clp` | Entero, $10.000–$65.000 | Cargo mensual en pesos chilenos |
| `uso_mensual_horas` | Decimal, 2–82 | Horas mensuales de uso del servicio |
| `tickets_90d` | Entero, 0–6 | Solicitudes de soporte en los últimos 90 días |
| `satisfaccion_0_10` | Decimal, 0–10 | Puntuación de satisfacción previa al abandono |
| `meses_mora_12m` | Entero, 0–3 | Meses con mora en los últimos doce meses |
| `descuento_pct` | Entero, 0, 5, 10, 15 o 20 | Porcentaje de descuento aplicado |
| `reajuste_reciente` | Entero, 0 o 1 | Indicador de reajuste de precio reciente |
| `abandono` | Entero, 0 o 1 | Variable objetivo sintética. 1 identifica abandono |

El generador incorpora efectos lineales, interacciones entre variables, curvatura y ruido. Ordena los puntajes latentes para producir 1.269 registros con abandono y 1.731 sin abandono, como indica el manual. Las columnas y la fórmula fueron definidas para esta reconstrucción. La semilla permite regenerar el CSV incluido en el ZIP.
