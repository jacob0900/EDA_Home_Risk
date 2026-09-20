# EDA y modelo de riesgo crediticio — versión 2

Reescritura de `Entregable_Modelo.ipynb` a partir del diagnóstico de la entrega
anterior. El análisis original era correcto; lo que fallaba era su capacidad de
demostrarlo. Esta versión corrige eso por construcción.

## Archivos

| Archivo | Qué es |
|---|---|
| `EDA_Home_Credit_v2.ipynb` | El entregable. 101 celdas, una sola pasada de principio a fin. |
| `tests/auditar_notebook.py` | Comprueba que un `.ipynb` ejecutado es evidencia válida. |
| `tests/generar_fixture.py` | Conjunto sintético con el esquema de Home Credit, para probar sin los datos reales. |
| `Entregable_Modelo.ipynb` | Versión anterior. Se conserva para comparar. |

## Cómo se ejecuta

```bash
# 1. Los ocho .csv de Kaggle (home-credit-default-risk) en cualquier carpeta.
#    El cuaderno los busca solo en Escritorio, Documentos, Descargas, Datasets
#    y sus equivalentes en ingles, dentro y fuera de OneDrive, hasta 4 niveles.
#    No hace falta que esten todos en la misma carpeta.
#    Si aun asi no los encuentra, indiqueselo desde el propio cuaderno:
#        import os; os.environ['HOME_CREDIT_DIR'] = r'C:\ruta\a\los\csv'

# 2. Reiniciar el kernel y ejecutar TODO de una vez. No por partes.
#    En Jupyter: Kernel -> Restart Kernel and Run All Cells

# 3. Comprobar que la ejecución sirve como evidencia antes de entregar:
python tests/auditar_notebook.py EDA_Home_Credit_v2.ipynb
```

El paso 3 debe terminar en `APTO`. Si dice `NO APTO`, el cuaderno no está listo
y el propio mensaje indica por qué.

## Qué corrige, y por qué importaba

El docente señaló tres cosas: que el cuaderno nunca se ejecutó de corrido en una
sola sesión, que arrastraba rutas absolutas de al menos dos computadores, y que
tenía una celda cuya salida no correspondía al código mostrado. Las tres eran la
misma crítica: **el documento ya no podía probar lo que afirmaba**. Basta una
celda con salida imposible para que un lector riguroso deje de poder confiar en
las demás sin re-ejecutarlas.

| Gravedad | Problema anterior | Corrección |
|---|---|---|
| Alta | La fase de modelado nunca se ejecutó | El modelo está en el mismo cuaderno (sección 7) y corre en la misma pasada |
| Alta | Celdas 6 y 103 con salida imposible | Ejecución lineal única; `tests/auditar_notebook.py` lo verifica |
| Media | Fase 3 con salidas pero sin contador de ejecución | Un solo kernel, sin traspasos por disco entre fases |
| Media | El desajuste train/test se medía pero no decidía nada | La sección 5 lo mide y **excluye** lo inestable (ver abajo) |
| Baja | 13 rutas `C:\Users\...` en las salidas | Rutas resueltas en ejecución y mostradas en forma relativa |
| Baja | Redundancia medida y no tratada | La sección 6 poda por conglomerados y registra las equivalencias |

## El cambio de fondo: la sección 5

La versión anterior descubrió que la cobertura del historial difiere entre
`train` y `test`, lo verificó bien contra las tablas crudas, y entregó igualmente
las 789 variables al modelo. Un hallazgo que no cambia ninguna decisión posterior
no es un hallazgo.

La sección 5 lo mide con cuatro instrumentos —diferencia de cobertura, PSI, KS y
validación adversarial— y produce una **lista de exclusión explícita**. Los
umbrales están fijados en la celda 0.2, *antes* de mirar los datos, para que la
decisión no pueda acomodarse al resultado.

La celda 5.5 comprueba que la decisión sirvió: repite la validación adversarial
solo con las variables conservadas. Si el AUC no baja hacia 0,5, el
desplazamiento estaba en otra parte y hay que declararlo como limitación.

Nada de esta sección usa el `TARGET` —`application_test` no lo tiene—, así que
comparar las dos particiones no es fuga de información sino diagnóstico de
validez externa.

## Dónde busca los datos

La celda 0.3 indexa **cada archivo por separado**, así que los ocho no tienen que
estar en la misma carpeta: al descomprimir el conjunto es habitual que parte
quede en una subcarpeta y parte en otra.

Comprueba siempre con `os.path.isfile`, nunca con `exists`. Eso importa porque
algunas herramientas de descompresión crean una **carpeta** llamada
`application_train.csv`: `exists` la da por buena y la lectura revienta después
con `PermissionError`. Cuando un mismo archivo aparece en varios sitios gana el
que esté en la carpeta con más archivos del conjunto, de modo que el conjunto
queda coherente.

El caché de parquet se escribe **junto al cuaderno**, no en la carpeta de datos.
Si los datos están en OneDrive, dejar allí varios GB de parquet los subiría a la
nube durante horas. Se puede cambiar con `HOME_CREDIT_CACHE`.

## Presupuesto de memoria

Diseñado para **8 GB**, que es el caso en el que la versión anterior fallaba con
`MemoryError`. Tres medidas: todo agregado nace en `float32`; cada tabla fuente se
libera en cuanto entrega su agregado; y la matriz unida se deja en disco para
leer después solo las columnas que sobreviven a las secciones 5 y 6.

## Verificación hecha sobre este cuaderno

El cuaderno se ejecutó entero contra el fixture sintético de
`tests/generar_fixture.py` —mismo esquema, mismos nombres de columna, mismos
centinelas y mismas asimetrías de cobertura, a escala reducida—: 46 celdas de
código en orden, 702 líneas de salida, **0 avisos y 0 errores**.

Esa prueba verifica el **código**, no los números: el `TARGET` del fixture es
ruido, así que las cifras de esa corrida no significan nada. De hecho eso mismo
sirve de prueba de fuga: con una etiqueta aleatoria el modelo reporta AUC ≈ 0,50
sobre prueba, que es lo que debe ocurrir si el pipeline no filtra información.

**Los números reales solo existen cuando usted ejecute el cuaderno sobre los
datos de Kaggle.** Se entrega sin salidas a propósito: un cuaderno con salidas
que nadie generó en esta versión sería exactamente el defecto que se corrigió.
