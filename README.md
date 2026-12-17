# Laboratorios U1_M5 resueltos

Diplomado en Inteligencia Artificial, INACAP. Módulo 5, Unidad 1. Caso ficticio de abandono de clientes.

Esta solución se reconstruyó a partir de `Manual_Laboratorios_M5_U1.docx`. El archivo `SIAE-DL-3.0.zip` no estaba disponible. El CSV y el código de esta entrega son propios. Se conserva el tamaño de la base, el balance de clases y el protocolo experimental descrito en el manual. Las cifras corresponden a la ejecución de esta solución.

## Ejecutar desde VS Code

Descomprime el ZIP y abre la carpeta `Laboratorio_U1_M5` en VS Code. En la terminal PowerShell ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/generar_dataset.py
.\.venv\Scripts\python.exe src/laboratorio_01.py
.\.venv\Scripts\python.exe src/laboratorio_02.py
```

Si tu instalación reconoce `py`, puedes usar `py -3.12 -m venv .venv` para el primer comando. La ejecución se verificó con Python 3.12.16, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1 y Pillow 13.0.0. Los comandos usan el intérprete del entorno sin activar el script de PowerShell. La generación del CSV es reproducible con semilla 42. Si el CSV incluido permanece intacto, puedes empezar directamente por el Laboratorio 1.

El Laboratorio 1 guarda la línea base y las dos variaciones del manual en un mismo CSV. Las opciones `--eta` e `--iteraciones` permiten añadir una configuración al ejecutar el mismo script.

## Opción Keras 3 con PyTorch

La ejecución incluida del MLP usa NumPy e implementa propagación hacia adelante, retropropagación y SGD por minilotes. El proyecto también incorpora el modo Keras 3 con PyTorch para seguir la API del manual. Esta opción quedó sin ejecutar en el entorno de elaboración por falta de esas dependencias.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-keras.txt
.\.venv\Scripts\python.exe src/laboratorio_02.py --backend keras
```

Las salidas de esta opción se guardan en las subcarpetas `keras/` de `resultados/laboratorio_02/` y `models/`. Las métricas pueden variar con el orden de los lotes y la aritmética de cada biblioteca.

## Archivos y evidencias

| Ruta | Contenido |
|---|---|
| `data/` | CSV de 3.000 clientes sintéticos y diccionario de las variables. |
| `resultados/laboratorio_01/` | Neurona manual, salidas AND/XOR, distribución de las particiones, métricas de las tres ejecuciones del perceptrón y matriz de confusión en validación. |
| `resultados/laboratorio_02/` | Salida XOR de la red, comparación de validación, historial por época, gráfico de pérdidas, decisión de selección, comparación y matrices en prueba. |
| `models/` | Pesos y sesgos del MLP seleccionado y escalador ajustado en entrenamiento. Para calcular entradas escaladas se usa `(x - media) / escala`, en el orden de filas de `escalador.csv`. |

Ambos laboratorios usan las mismas particiones estratificadas y el MLP se selecciona por F1 de validación. Solo después se evalúan el modelo elegido y el perceptrón fijo en prueba. La clase positiva es `abandono = 1`. Las matrices tienen la clase real en filas y la predicha en columnas.
