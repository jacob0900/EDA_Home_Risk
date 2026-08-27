# EDA — Anomalías en la actividad sísmica regional

Notebook: **`EDA_Sismos_Anomalia_Regional.ipynb`**
Dataset: `Significant_Earthquakes.xlsx` (catálogo USGS, ~115.500 sismos, 22 variables)

## Pregunta de investigación

> ¿La actividad sísmica **reciente** de una región está **estadísticamente fuera de lo esperado**
> respecto a su **comportamiento histórico**?

Se responde **sin machine learning**, sólo con modelos estadísticos clásicos.

## Cómo ejecutarlo

1. Instalar dependencias (una sola vez):

   ```
   pip install pandas numpy scipy matplotlib seaborn openpyxl
   ```

2. Indicar dónde está el archivo. El notebook lo busca solo en las rutas habituales
   (incluida `C:\Users\jacob\OneDrive\Escritorio\Datasets\`). Si no lo encuentra, editar
   la constante `RUTA_DATOS` en la celda de carga (sección 2.1).

3. Ejecutar todas las celdas en orden. Tarda unos minutos: la lectura del Excel de 15 MB
   es la parte más lenta.

Al final se exportan dos archivos:

- `resultados_anomalias_por_region.csv` — diagnóstico estadístico por región
- `panel_region_mes.csv` — panel región × mes usado en todo el análisis

## Idea central

El catálogo es una lista de eventos puntuales, no una tabla modelable. Se agrega a un
**panel región × mes** (celdas de 5°×5°, incluyendo los meses con cero sismos) y se
compara la tasa reciente de cada región contra su propia tasa histórica.

El modelo nulo es el **proceso de Poisson**: `N ~ Poisson(λ_r)`. Una región está "fuera
de lo esperado" cuando la probabilidad de su conteo reciente bajo `λ_r` es menor que α,
corrigiendo por el número de regiones evaluadas.

## Modelos clásicos utilizados

| Modelo | Para qué |
|---|---|
| Proceso de Poisson — test exacto condicional (binomial) | contrastar dos tasas |
| Corrección cuasi-Poisson | amplía la varianza por el agrupamiento en réplicas |
| Estandarización indirecta | descuenta la deriva global del catálogo |
| Ley de Gutenberg–Richter (MLE de Aki) + test de Utsu | cambio en la proporción de sismos grandes |
| Carta de control de Shewhart + reglas de Western Electric | *cuándo* empezó la desviación |
| Benjamini–Hochberg (FDR) | control de la multiplicidad entre cientos de regiones |

## Estructura del notebook

| Sección | Contenido |
|---|---|
| 1 | Planteamiento, definición operativa de "fuera de lo esperado", roles de las variables |
| 2 | **ETL**: auditoría, limpieza, completitud del catálogo, ingeniería de variables, imputación comparada, panel región × mes, división temporal 80/20 |
| 3 | **Univariado**: momentos, asimetría y curtosis, histograma+KDE+boxplot, Gutenberg–Richter |
| 4 | **Bivariado**: Pearson / Spearman / Kendall, boxplots múltiples, Kruskal–Wallis, χ² y V de Cramér, autocorrelación |
| 5 | **Inferencial**: Shapiro–Wilk, D'Agostino, K–S, Anderson–Darling, Q–Q plots, índice de dispersión, exponencialidad, homogeneidad entre periodos, detección de atípicos |
| 6 | **Núcleo**: deriva global, test de tasas por región, ranking, mapa, test de Utsu, cartas de control, clasificación final |
| 7 | **Transformaciones**: log, Anscombe, Freeman–Tukey, Box–Cox, retornos logarítmicos y volatilidad |
| 8 | Resumen ejecutivo, recomendaciones, limitaciones, trazabilidad con los lineamientos |

## Tres decisiones metodológicas que condicionan el resultado

1. **Recorte por completitud del catálogo.** El número de sismos registrados por año se
   multiplica a partir de los años 70 por mejoras de la red sismológica, no por sismicidad.
   Usar los datos anteriores como línea base inventaría anomalías. El notebook detecta el
   año de corte con un criterio objetivo.

2. **Estandarización indirecta.** Si la tasa global del catálogo tiene deriva entre ambos
   periodos, *todas* las regiones parecen anómalas. El esperado de cada región se corrige
   por el factor global, de modo que la pregunta pasa a ser si la región cambió **más que
   el conjunto**. En la ejecución de prueba esta corrección redujo las regiones señaladas
   de 189 a 2.

3. **Corrección cuasi-Poisson.** Los sismos se agrupan en réplicas, así que la varianza
   excede a la media (φ > 1) y el test de Poisson puro produciría falsos positivos.

## División 80/20

Es **cronológica, no aleatoria**: el 80 % más antiguo es la línea base (*train*) y el 20 %
más reciente es el periodo evaluado (*test*). Una partición aleatoria mezclaría meses de
distintas épocas en ambos conjuntos y el "histórico" contendría información del futuro.

## Limitación importante

Este análisis **detecta desviaciones estadísticas respecto a una línea base histórica**.
**No predice terremotos**: la predicción sísmica determinista (lugar, tiempo y magnitud)
no es hoy posible, y ninguna de estas técnicas debe presentarse como tal.
