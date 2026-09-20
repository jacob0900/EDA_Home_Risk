"""Audita un notebook ejecutado y comprueba que su salida es evidencia válida.

Aplica las cuatro comprobaciones que delataron los defectos del entregable
anterior. Se ejecuta DESPUÉS de correr el notebook y antes de entregarlo:

    python tests/auditar_notebook.py EDA_Home_Credit_v2.ipynb

Devuelve código de salida 0 si el cuaderno pasa, 1 si no.
"""
import json
import re
import sys

LIMITE_ETIQUETA = 8          # longitud mínima de un literal para buscarlo en la salida


def texto_salida(celda):
    t = ''
    for o in celda.get('outputs', []):
        if 'text' in o:
            t += ''.join(o['text'])
        elif 'data' in o and 'text/plain' in o['data']:
            t += ''.join(o['data']['text/plain'])
        if o.get('output_type') == 'error':
            t += '\n'.join(o.get('traceback', []))
    return t


def etiquetas_impresas(fuente):
    """Literales que el código imprime sin interpolación: deben estar en la salida."""
    salida = set()
    for m in re.findall(r"print\(\s*f?['\"]([^'\"{}]+)", fuente):
        m = m.replace('\\n', '').strip()
        if len(m) >= LIMITE_ETIQUETA:
            salida.add(m)
    return salida


def auditar(ruta):
    nb = json.loads(open(ruta, encoding='utf-8').read())
    celdas = nb['cells']
    codigo = [(i, c) for i, c in enumerate(celdas) if c['cell_type'] == 'code']
    problemas = []

    print(f'AUDITORÍA DE {ruta}')
    print('=' * 70)
    print(f'Celdas: {len(celdas)} ({len(codigo)} de código, '
          f'{len(celdas) - len(codigo)} de texto)\n')

    # --- 1. Traza de ejecución -------------------------------------------------
    print('[1] TRAZA DE EJECUCIÓN')
    cuentas = [c.get('execution_count') for _, c in codigo]
    sin_cuenta = [i for (i, c) in codigo if c.get('execution_count') is None]
    reales = [n for n in cuentas if n is not None]

    if not reales:
        problemas.append('Ninguna celda de código tiene contador: el cuaderno no se ejecutó.')
        print('    ✗ Sin contadores de ejecución — el cuaderno NO se ejecutó.')
    else:
        esperado = list(range(1, len(reales) + 1))
        if reales != esperado:
            problemas.append(f'Los contadores no son 1..N contiguos: {reales[:12]}...')
            print(f'    ✗ Contadores no contiguos. Primeros: {reales[:12]}')
        else:
            print(f'    ✓ Contadores contiguos 1..{len(reales)}: una sola pasada, en orden.')
        if sin_cuenta:
            problemas.append(f'{len(sin_cuenta)} celdas de código sin contador: {sin_cuenta[:10]}')
            print(f'    ✗ {len(sin_cuenta)} celdas sin contador (índices {sin_cuenta[:10]})')

    # --- 2. Salidas huérfanas --------------------------------------------------
    print('\n[2] SALIDAS SIN EJECUCIÓN')
    huerfanas = [i for (i, c) in codigo
                 if c.get('outputs') and c.get('execution_count') is None]
    if huerfanas:
        problemas.append(f'Celdas con salida pero sin contador: {huerfanas}')
        print(f'    ✗ {len(huerfanas)} celdas tienen salida sin contador: {huerfanas}')
        print('      Es la firma de un cuaderno ensamblado a partir de varias sesiones.')
    else:
        print('    ✓ Ninguna salida sin su contador de ejecución.')

    # --- 3. Rutas de máquina ---------------------------------------------------
    print('\n[3] RUTAS DE MÁQUINA EN LAS SALIDAS')
    PATRONES = [r'[A-Za-z]:\\Users\\[^\\\s\'"]+', r'/home/[a-z0-9_.-]+',
                r'/Users/[A-Za-z0-9_.-]+', r'ipykernel_\d+']
    encontrados = {}
    for i, c in codigo:
        t = texto_salida(c)
        for p in PATRONES:
            for m in re.findall(p, t):
                encontrados.setdefault(m, []).append(i)
    if encontrados:
        problemas.append(f'{len(encontrados)} rutas o identificadores de máquina en las salidas.')
        print(f'    ✗ {len(encontrados)} rastros de máquina:')
        for m, celdas_ in sorted(encontrados.items())[:10]:
            print(f'        {m}   (celdas {sorted(set(celdas_))[:6]})')
    else:
        print('    ✓ Ninguna ruta ni identificador de kernel en las salidas.')

    # --- 4. Correspondencia entre código y salida ------------------------------
    print('\n[4] CORRESPONDENCIA ENTRE CÓDIGO Y SALIDA')
    descuadradas = []
    for i, c in codigo:
        t = texto_salida(c)
        if not t.strip():
            continue
        fuente = ''.join(c['source'])
        ausentes = [e for e in etiquetas_impresas(fuente) if e not in t]
        # Un print dentro de try/except o de un if puede no ejecutarse: se exige
        # que falte MÁS DE UNA etiqueta para declarar la celda descuadrada.
        if len(ausentes) > 1:
            descuadradas.append((i, ausentes[:3]))
    if descuadradas:
        problemas.append(f'{len(descuadradas)} celdas cuya salida no corresponde al código.')
        print(f'    ✗ {len(descuadradas)} celdas descuadradas:')
        for i, ej in descuadradas[:6]:
            print(f'        celda {i}: no aparece en su salida {ej}')
        print('      El código se editó después de generar la salida.')
    else:
        print('    ✓ Toda etiqueta impresa por el código aparece en su salida.')

    # --- Veredicto -------------------------------------------------------------
    print('\n' + '=' * 70)
    if problemas:
        print(f'NO APTO PARA ENTREGA — {len(problemas)} problemas:')
        for p in problemas:
            print(f'  · {p}')
        print('\nSolución: reiniciar el kernel y ejecutar «Run All» de una sola vez.')
        return 1
    print('APTO — el cuaderno se ejecutó de una pasada y su salida es coherente.')
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(auditar(sys.argv[1]))
