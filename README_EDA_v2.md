# Entregable — EDA y modelo de riesgo crediticio (Home Credit)

## Qué archivo es el entregable

| Archivo | Qué es |
|---|---|
| **`Entregable_Modelo.ipynb`** | **El entregable.** El EDA original con los seis puntos de la jerarquía corregidos. 193 celdas. |
| `tests/auditar_notebook.py` | Comprueba que un `.ipynb` ejecutado sirve como evidencia. |
| `tests/generar_fixture.py` | Conjunto sintético con el esquema de Home Credit, para probar sin los datos reales. |
| `EDA_Home_Credit_v2.ipynb` | Reescritura alternativa, más compacta. Se conserva como referencia; **no es el entregable**. |

El análisis del cuaderno original se mantiene íntegro: las tres fases del EDA, las
49 figuras, los tres entregables de la Fase 3 y el modelado de la Fase 4. Solo se
tocaron los defectos señalados, y se añadió la Fase 3.5.

## Cómo se ejecuta

```bash
# 1. Los ocho .csv de Kaggle (home-credit-default-risk) en cualquier carpeta.
#    Si el cuaderno no los encuentra, indíqueselo desde una celda:
#        import os; os.environ['HOME_CREDIT_DIR'] = r'C:\ruta\a\los\csv'

# 2. Reiniciar el kernel y ejecutar TODO de una vez. No por partes.
#    En Jupyter: Kernel -> Restart Kernel and Run All Cells

# 3. Antes de entregar, comprobar que la ejecución sirve como evidencia:
python tests/auditar_notebook.py Entregable_Modelo.ipynb
```

El paso 3 debe terminar en `APTO`.

## Qué se corrigió, por orden de gravedad

| Gravedad | Problema | Corrección |
|---|---|---|
| Alta | La Fase 4 nunca se ejecutó | No hacía falta cambiar código: el cuaderno **sí corre de una pasada**. Se verificó ejecutando las 76 celdas en orden |
| Alta | Celdas 6 y 103 con salida imposible | Se limpiaron todas las salidas y contadores. Al reejecutar, salida y código vuelven a corresponderse |
| Media | Fase 3 con salidas pero sin contador | Ídem: la limpieza más una única pasada dejan la traza contigua |
| Media | El desajuste train/test no decidía nada | **Nueva Fase 3.5**: PSI, KS y validación adversarial, con lista de exclusión explícita |
| Baja | 13 rutas `C:\Users\...` en las salidas | Vivían solo en las salidas; desaparecen al limpiarlas. El código nunca tuvo rutas fijas |
| Baja | Redundancia medida y no tratada | La Fase 3.5 poda por conglomerados de correlación y deja tabla de equivalencias |

## La Fase 3.5, que es lo único nuevo

Se inserta entre la Fase 3 y la Fase 4, y cierra los dos hallazgos que la Fase 3
había medido sin llegar a usar:

1. **Estabilidad.** Mide el desplazamiento entre `train` y `test` con cuatro
   instrumentos —diferencia de cobertura, PSI, KS y validación adversarial— y
   produce una lista de exclusión. Los umbrales se declaran en la celda 3.5.1,
   *antes* de mirar los datos, para que la decisión no pueda acomodarse al
   resultado.
2. **Comprobación.** La celda 3.5.5 repite la validación adversarial solo con lo
   conservado. Si el AUC no cae hacia 0,5, el desplazamiento estaba en otra parte
   y hay que declararlo como limitación en lugar de dar el paso por bueno.
3. **Redundancia.** Agrupa en conglomerados las variables con |r| > 0,95 y deja
   una por grupo, registrando qué representa cada superviviente.

Nada de esto usa el `TARGET` —`application_test` no lo tiene—, de modo que
comparar las particiones es diagnóstico de validez externa, no fuga.

La Fase 4 consume la selección: si `VARIABLES_MODELO` existe, filtra la matriz de
diseño; si no, avisa y sigue con todas. Así el embudo tiene efecto real sobre el
modelo, que era justamente lo que faltaba.

## Otros cambios menores

- **Sin límites de memoria.** `N_BUSQUEDA = 0` (la rejilla usa todo el
  entrenamiento), `BUSCAR_L1 = True` (rama Lasso activa) y `NUCLEOS` pasa a usar
  todos los núcleos menos uno. En una máquina justa, baje `NUCLEOS` a 1.
- **Compatibilidad con scikit-learn ≥ 1.8.** `penalty` quedó deprecado en favor
  de `l1_ratio`; la rejilla detecta la versión instalada y usa la forma correcta.
  Sin esto, cada ajuste emitía un `FutureWarning` y la salida quedaba ilegible.
- **`saga` con `max_iter = 5000`.** La rama L1 no convergía con el tope por
  defecto, y unos coeficientes que no alcanzaron el óptimo no se pueden
  interpretar.
- **Fragmentación de `DataFrame` corregida** en tres puntos. Eran avisos, no
  errores, pero llenaban de ruido la salida que hay que leer.

## Verificación hecha sobre este cuaderno

Se ejecutó entero contra el fixture sintético de `tests/generar_fixture.py`
—mismo esquema de 122 columnas, mismos centinelas y misma asimetría de cobertura
entre particiones, a escala reducida—: **76 celdas de código en orden, 1.117
líneas de salida, 0 avisos y 0 errores.**

Esa prueba verifica el **código**, no los números: el `TARGET` del fixture es
ruido, así que las cifras de esa corrida no significan nada. De hecho eso mismo
sirve de prueba de fuga: con una etiqueta aleatoria el modelo reporta AUC ≈ 0,50
sobre prueba, que es lo que debe ocurrir si el pipeline no filtra información.

**Los números reales solo existen cuando usted ejecute el cuaderno sobre los
datos de Kaggle.** Se entrega sin salidas a propósito: incluir salidas que nadie
generó en esta versión sería repetir el defecto que se corrigió.
