# Pronóstico mensual de demanda por producto — ML clásico vs modelo de series de tiempo

English: [README.md](README.md)

Demo reproducible para un piloto de modelo predictivo tabular: pronosticar el ingreso del mes siguiente por producto usando solo su historial de ventas, y comparar los modelos contra la regla que una empresa usa hoy.

Usa únicamente datos públicos — sin datos de clientes — y ningún proyecto entregado a cliente: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii).

## Datos

- Online Retail II: transacciones de un mayorista de regalos del Reino Unido, de diciembre de 2009 a diciembre de 2011.
- 24 meses completos tras la limpieza (2009-12 a 2011-11); 4.876 productos.
- Limpieza: se eliminan duplicados exactos (las dos hojas se solapan en diciembre de 2010), notas crédito, cantidades o precios no positivos, códigos que no son producto (envío, comisiones, ajustes) y el último mes incompleto (diciembre de 2011).
- Serie a pronosticar: ingreso mensual (GBP) de los 100 productos de mayor ingreso (29 % del ingreso en productos). Una fila = un producto en un mes.

## Método — modelos tabulares

- Variables, calculadas solo con meses anteriores: lags 1, 2, 3 y 12; promedios móviles de 3 y 6 meses; mes del año; meses desde el inicio.
- Corte cronológico: entrenamiento de 2010-03 a 2011-05 (1.500 filas producto-mes); prueba de 2011-06 a 2011-11 (600 filas). El futuro nunca se usa para entrenar.
- Modelos: Random Forest (500 árboles, `min_samples_leaf=3`, `max_features=0.7`) y HistGradientBoosting (`loss="absolute_error"`, 300 iteraciones, tasa de aprendizaje 0,05). Los hiperparámetros se fijaron de antemano, no se ajustaron sobre la prueba.
- Líneas base: último mes, mismo mes del año anterior, promedio de los últimos 3 meses.
- Métrica: WAPE = error absoluto total / ingreso real total (menor es mejor).

### Resultados

| modelo | WAPE | MAE (GBP) |
|---|---|---|
| Gradient Boosting | 0,433 | 1.196 |
| Random Forest | 0,440 | 1.218 |
| Promedio 3 meses | 0,462 | 1.278 |
| Último mes | 0,487 | 1.346 |
| Mismo mes año anterior | 0,579 | 1.602 |

Los dos modelos superan a la mejor línea base (43,3 % vs 46,2 % de error), una mejora moderada. El mes anterior concentra casi toda la señal; el promedio de 3 meses y el mismo mes del año anterior aportan algo.

**Importancia de variables (Random Forest, permutación):** ventas del mes anterior 494; promedio 3 meses 43; mismo mes año anterior 42; ventas hace 2 meses 27.
**Importancia de variables (Gradient Boosting, permutación):** ventas del mes anterior 278; mismo mes año anterior 59; promedio 3 meses 43; mes del año 41.

![forecast](forecast.png)

## Contraste — Timestral (modelo de base de series de tiempo, zero-shot)

[Timestral](https://huggingface.co/collections/mistralai/timestral) es la familia de modelos de base de series de tiempo de Mistral AI (5M a 209M parámetros). Pronostica sin entrenar, admite covariables y entrega 21 cuantiles (intervalos de probabilidad).

Misma tarea, mismos 600 pronósticos (jun–nov 2011), evaluados con ventana expansiva: para cada mes de prueba, el contexto es todo el historial real anterior. Sin entrenamiento. Covariables conocidas: seno y coseno del mes y una bandera de diciembre. Ver `timestral_eval.py` y `timestral_results.md`.

| modelo | covariables | WAPE | cobertura intervalo 80 % |
|---|---|---|---|
| Timestral-5M | seno/coseno del mes, bandera de diciembre | 0,433 | 0,82 |
| Timestral-209M | seno/coseno del mes, bandera de diciembre | 0,441 | 0,79 |
| Timestral-209M | ninguna | 0,452 | 0,78 |
| Timestral-123M | ninguna | 0,452 | 0,79 |
| Timestral-5M | ninguna | 0,458 | 0,77 |
| Timestral-28M | ninguna | 0,469 | 0,76 |

Timestral-5M con las covariables de mes empata con el Gradient Boosting entrenado (0,433) y además da intervalos calibrados (el intervalo del 80 % cubre el 82 % de los casos reales), sin entrenamiento. Sin covariables queda al nivel del promedio de 3 meses. Los tamaños grandes de Timestral no ayudan con contextos mensuales de 18–23 puntos.

**Kumo-TS (NVIDIA, Apache-2.0):** no se evaluó. Es un modelo basado en MOMENT (~340M parámetros) que espera ventanas de 256–2048 pasos y recomienda 8–16 GB de RAM y 50 GB de disco; estas series mensuales tienen 18–23 puntos. Queda para un piloto donde el cliente tenga historia diaria u horaria.

## Contraste — Kumo-Tabular (modelo de base tabular, zero-shot)

[Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) es el modelo de base tabular de NVIDIA (small, medium, large). No se entrena con los datos: las filas de entrenamiento etiquetadas se pasan como ejemplos en contexto al predecir, y la salida son 999 cuantiles por fila. Mismas variables, mismo corte cronológico y mismas 600 filas de prueba que `train.py` (a diferencia de Timestral, que usó ventana expansiva de series de tiempo). `num_estimators=8`; ver `kumo_tabular_eval.py` y `kumo_tabular_results.md`.

| modelo | WAPE | MAE (GBP) | cobertura intervalo 80 % |
|---|---|---|---|
| Kumo-Tabular-medium | 0,409 | 1.132 | 0,90 |
| Kumo-Tabular-small | 0,411 | 1.137 | 0,90 |
| Kumo-Tabular-large | 0,418 | 1.156 | 0,89 |

Kumo-Tabular supera al Gradient Boosting entrenado en este conjunto tabular pequeño (0,409 vs 0,433) sin entrenar, y los tres tamaños están cerca. Su intervalo del 80 % es conservador (cubre alrededor del 90 % de los casos reales). La inferencia corre en CPU y tarda unos minutos para los tres tamaños; los pesos usan licencia OpenMDW 1.1 y el código de `structured-data-models` es Apache-2.0.

## Dónde falla

Los totales mensuales muestran que el modelo sigue bien los meses normales (julio, agosto, octubre) y subestima noviembre, el pico de Navidad (324.833 GBP pronosticados vs 420.481 GBP reales). Solo hay un año de historia con un diciembre completo, así que los modelos no pueden aprender ese pico estacional. En un piloto real se usaría la historia del propio cliente (idealmente 24 meses o más) y se diría de entrada si alcanza o no.

## Cómo correrlo

```bash
pip install -r requirements.txt
python test_demo.py
python train.py
```

La primera ejecución descarga los datos (45 MB) en `data/`. `train.py` tarda unos 90 segundos en un portátil y genera `results.md`, `forecast.png` y `test_predictions.csv`.

Comparación opcional con Timestral (basta con CPU; los pesos se descargan de Hugging Face):

```bash
pip install -r requirements-timestral.txt
python timestral_eval.py
```

Genera `timestral_results.md` y `timestral_results.csv`.

Comparación opcional con Kumo-Tabular (basta con CPU; los pesos se descargan de Hugging Face):

```bash
pip install -r requirements-kumo.txt
python kumo_tabular_eval.py
```

Genera `kumo_tabular_results.md` y `kumo_tabular_results.csv`; tarda unos minutos.

## Estructura del repositorio

```
train.py                 limpia datos, arma variables, entrena y evalúa los modelos tabulares
timestral_eval.py        evaluación zero-shot de la familia Timestral
kumo_tabular_eval.py     evaluación zero-shot de Kumo-Tabular (small, medium, large)
test_demo.py             autochequeo de limpieza, variables y métrica
results.md               resultados tabulares (generado por train.py)
timestral_results.md     resultados del modelo de base (generado por timestral_eval.py)
kumo_tabular_results.md  resultados del modelo de base tabular (generado por kumo_tabular_eval.py)
forecast.png             real vs pronóstico, totales mensuales (generado por train.py)
test_predictions.csv     pronósticos por producto-mes (generado por train.py)
```

## Licencias

- Código de este repositorio: MIT (ver `LICENSE`).
- Datos: Online Retail II de Daqing Chen (2012), UCI Machine Learning Repository, Creative Commons Attribution 4.0 International (confirmada en la ficha de UCI el 23 de diciembre de 2026). El repositorio no redistribuye los datos; `train.py` los descarga.
- Código de `timestral`: Apache-2.0. Pesos: licencia MIT modificada, gratuita para empresas con ingresos mensuales consolidados globales menores a USD 20 millones.
- Código de `structured-data-models`: Apache-2.0. Pesos de Kumo-Tabular: OpenMDW 1.1.

## Qué no afirma este demo

- No usa datos de clientes ni un proyecto entregado a cliente.
- No promete un nivel de precisión: cada piloto se mide contra la línea base actual con los datos del propio cliente.
- No incluye integración, inferencia en tiempo real, mantenimiento ni modelos de lenguaje.
