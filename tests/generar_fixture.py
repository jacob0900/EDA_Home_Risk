"""Genera un conjunto sintetico con el ESQUEMA de Home Credit Default Risk.

No reproduce los datos reales: reproduce su estructura -- nombres de columna,
tipos, llaves, cardinalidades, centinelas y asimetrias de cobertura -- a escala
reducida, para poder ejecutar el notebook de cabo a rabo y comprobar que corre.

Uso:  python tests/generar_fixture.py [directorio_destino]
"""
import os
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20260920)
N_TRAIN, N_TEST = 6_000, 1_500


def _elige(opciones, n, p=None):
    return RNG.choice(opciones, size=n, p=p)


def construir_application(ids, con_target):
    n = len(ids)
    d = {'SK_ID_CURR': ids}
    if con_target:
        d['TARGET'] = RNG.binomial(1, 0.0807, n).astype('int64')

    d['NAME_CONTRACT_TYPE'] = _elige(['Cash loans', 'Revolving loans'], n, [0.90, 0.10])
    # 'XNA' aparece en 4 filas de las 307.511 reales: se conserva la rareza.
    d['CODE_GENDER'] = _elige(['F', 'M', 'XNA'], n, [0.658, 0.3413, 0.0007])
    d['FLAG_OWN_CAR'] = _elige(['N', 'Y'], n, [0.66, 0.34])
    d['FLAG_OWN_REALTY'] = _elige(['Y', 'N'], n, [0.69, 0.31])
    d['CNT_CHILDREN'] = RNG.poisson(0.42, n)
    d['AMT_INCOME_TOTAL'] = np.round(RNG.lognormal(11.9, 0.5, n), -1)
    # el outlier de 117.000.000 del conjunto real
    d['AMT_INCOME_TOTAL'][RNG.integers(0, n)] = 117_000_000.0
    d['AMT_CREDIT'] = np.round(RNG.lognormal(13.1, 0.6, n), -3)
    d['AMT_ANNUITY'] = np.round(d['AMT_CREDIT'] / RNG.uniform(10, 40, n), -1)
    d['AMT_GOODS_PRICE'] = np.round(d['AMT_CREDIT'] * RNG.uniform(0.75, 1.0, n), -3)
    d['NAME_INCOME_TYPE'] = _elige(
        ['Working', 'Commercial associate', 'Pensioner', 'State servant', 'Unemployed'],
        n, [0.52, 0.23, 0.18, 0.07, 0.00])
    d['NAME_EDUCATION_TYPE'] = _elige(
        ['Secondary / secondary special', 'Higher education', 'Incomplete higher',
         'Lower secondary', 'Academic degree'], n, [0.71, 0.24, 0.033, 0.016, 0.001])
    d['NAME_FAMILY_STATUS'] = _elige(
        ['Married', 'Single / not married', 'Civil marriage', 'Separated',
         'Widow', 'Unknown'], n, [0.639, 0.148, 0.097, 0.064, 0.052, 0.000])
    d['NAME_HOUSING_TYPE'] = _elige(
        ['House / apartment', 'With parents', 'Municipal apartment',
         'Rented apartment', 'Office apartment', 'Co-op apartment'],
        n, [0.887, 0.048, 0.036, 0.016, 0.009, 0.004])
    d['NAME_TYPE_SUITE'] = _elige(
        ['Unaccompanied', 'Family', 'Spouse, partner', 'Children', None],
        n, [0.81, 0.13, 0.037, 0.018, 0.005])
    d['REGION_POPULATION_RELATIVE'] = np.round(RNG.uniform(0.00029, 0.0725, n), 6)
    d['DAYS_BIRTH'] = -RNG.integers(7_489, 25_229, n)

    # DAYS_EMPLOYED: el centinela 365243 marca a pensionados y desempleados (18,01 %)
    emp = -RNG.integers(1, 17_912, n).astype('float64')
    pensionado = d['NAME_INCOME_TYPE'] == 'Pensioner'
    emp[pensionado] = 365_243
    d['DAYS_EMPLOYED'] = emp.astype('int64')

    d['DAYS_REGISTRATION'] = -RNG.integers(0, 24_672, n).astype('float64')
    d['DAYS_ID_PUBLISH'] = -RNG.integers(0, 7_197, n)
    # OWN_CAR_AGE solo existe si el cliente tiene automovil: faltante estructural
    _edad_auto = RNG.integers(0, 65, n).astype('float64')
    _edad_auto[d['FLAG_OWN_CAR'] == 'N'] = np.nan
    d['OWN_CAR_AGE'] = _edad_auto
    d['WEEKDAY_APPR_PROCESS_START'] = _elige(
        ['TUESDAY', 'WEDNESDAY', 'MONDAY', 'THURSDAY', 'FRIDAY', 'SATURDAY', 'SUNDAY'], n)
    d['HOUR_APPR_PROCESS_START'] = RNG.integers(0, 24, n)
    d['DAYS_LAST_PHONE_CHANGE'] = -RNG.integers(0, 4_292, n).astype('float64')
    # ORGANIZATION_TYPE 'XNA' se solapa con los pensionados: faltante estructural
    org = _elige(['Business Entity Type 3', 'Self-employed', 'Other',
                  'Medicine', 'Government', 'School'], n)
    org[pensionado] = 'XNA'
    d['ORGANIZATION_TYPE'] = org
    d['OCCUPATION_TYPE'] = _elige(['Laborers', 'Sales staff', 'Core staff',
                                   'Managers', 'Drivers', None], n,
                                  [0.18, 0.10, 0.09, 0.07, 0.06, 0.50])
    d['CNT_FAM_MEMBERS'] = (d['CNT_CHILDREN'] + RNG.integers(1, 3, n)).astype('float64')

    for c in ('REGION_RATING_CLIENT', 'REGION_RATING_CLIENT_W_CITY'):
        d[c] = _elige([1, 2, 3], n, [0.15, 0.74, 0.11])
    for c in ('REG_CITY_NOT_LIVE_CITY', 'REG_CITY_NOT_WORK_CITY',
              'LIVE_CITY_NOT_WORK_CITY', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE',
              'FLAG_PHONE', 'FLAG_EMAIL', 'FLAG_MOBIL', 'FLAG_CONT_MOBILE',
              'REG_REGION_NOT_LIVE_REGION', 'REG_REGION_NOT_WORK_REGION',
              'LIVE_REGION_NOT_WORK_REGION'):
        d[c] = RNG.binomial(1, 0.2, n)

    # Puntajes externos: los predictores mas fuertes, con faltantes muy dispares
    for col, tasa in (('EXT_SOURCE_1', 0.5638), ('EXT_SOURCE_2', 0.0021),
                      ('EXT_SOURCE_3', 0.1983)):
        v = RNG.beta(2, 2, n)
        v[RNG.random(n) < tasa] = np.nan
        d[col] = v

    # Bloque de vivienda: 3 codificaciones (_AVG/_MODE/_MEDI) del mismo atributo,
    # ~69 % faltante en bloque. Es la fuente principal de colinealidad.
    falta_vivienda = RNG.random(n) < 0.6987
    for base in ('APARTMENTS', 'BASEMENTAREA', 'YEARS_BEGINEXPLUATATION',
                 'YEARS_BUILD', 'COMMONAREA', 'ELEVATORS', 'ENTRANCES',
                 'FLOORSMAX', 'FLOORSMIN', 'LANDAREA', 'LIVINGAPARTMENTS',
                 'LIVINGAREA', 'NONLIVINGAPARTMENTS', 'NONLIVINGAREA'):
        nucleo = RNG.beta(2, 5, n)
        for suf, ruido in (('AVG', 0.0), ('MODE', 0.01), ('MEDI', 0.005)):
            v = np.clip(nucleo + RNG.normal(0, ruido, n), 0, 1)
            v[falta_vivienda] = np.nan
            d[f'{base}_{suf}'] = v
    _area = RNG.beta(2, 5, n)
    _area[falta_vivienda] = np.nan
    d['TOTALAREA_MODE'] = _area
    for c in ('FONDKAPREMONT_MODE', 'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE',
              'EMERGENCYSTATE_MODE'):
        v = _elige(['block of flats', 'reg oper account', 'No', 'Panel'], n).astype(object)
        v[falta_vivienda] = None
        d[c] = v

    # Entorno social: faltan los cuatro a la vez (0,33 %) y su ausencia es informativa
    falta_social = RNG.random(n) < 0.0033
    for c in ('OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE',
              'OBS_60_CNT_SOCIAL_CIRCLE', 'DEF_60_CNT_SOCIAL_CIRCLE'):
        v = RNG.poisson(1.4, n).astype('float64')
        v[falta_social] = np.nan
        d[c] = v
    d['OBS_30_CNT_SOCIAL_CIRCLE'][RNG.integers(0, n)] = 348.0

    # Consultas al buro: faltan las seis en bloque (13,5 %)
    falta_req = RNG.random(n) < 0.135
    for c in ('AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_DAY',
              'AMT_REQ_CREDIT_BUREAU_WEEK', 'AMT_REQ_CREDIT_BUREAU_MON',
              'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_YEAR'):
        v = RNG.poisson(0.3, n).astype('float64')
        v[falta_req] = np.nan
        d[c] = v

    # FLAG_DOCUMENT_*: casi todas constantes salvo la 3. Varianza ~cero.
    for k in range(2, 22):
        p = 0.71 if k == 3 else RNG.uniform(0.0000, 0.003)
        d[f'FLAG_DOCUMENT_{k}'] = RNG.binomial(1, p, n)

    return pd.DataFrame(d)


def construir_bureau(ids_todos):
    # 85,7 % de los solicitantes aparece en bureau
    con = ids_todos[RNG.random(len(ids_todos)) < 0.857]
    n_por = RNG.poisson(4.5, len(con)) + 1
    curr = np.repeat(con, n_por)
    n = len(curr)
    credit_sum = np.round(RNG.lognormal(12.0, 1.2, n), -2)
    d = {
        'SK_ID_CURR': curr,
        'SK_ID_BUREAU': np.arange(5_000_000, 5_000_000 + n),
        'CREDIT_ACTIVE': _elige(['Closed', 'Active', 'Sold', 'Bad debt'],
                                n, [0.628, 0.367, 0.004, 0.001]),
        'CREDIT_CURRENCY': _elige(['currency 1', 'currency 2'], n, [0.9992, 0.0008]),
        'DAYS_CREDIT': -RNG.integers(1, 2_923, n),
        'CREDIT_DAY_OVERDUE': np.where(RNG.random(n) < 0.0025, RNG.integers(1, 200, n), 0),
        'DAYS_CREDIT_ENDDATE': RNG.integers(-2_000, 31_199, n).astype('float64'),
        'DAYS_ENDDATE_FACT': -RNG.integers(1, 2_900, n).astype('float64'),
        'AMT_CREDIT_MAX_OVERDUE': np.where(RNG.random(n) < 0.35,
                                           RNG.lognormal(8, 1.5, n), np.nan),
        'CNT_CREDIT_PROLONG': RNG.binomial(1, 0.01, n),
        'AMT_CREDIT_SUM': credit_sum,
        'AMT_CREDIT_SUM_DEBT': np.where(RNG.random(n) < 0.7,
                                        credit_sum * RNG.uniform(0, 1.2, n), np.nan),
        'AMT_CREDIT_SUM_LIMIT': np.where(RNG.random(n) < 0.34,
                                         RNG.lognormal(9, 1.2, n), np.nan),
        'AMT_CREDIT_SUM_OVERDUE': np.zeros(n),
        'CREDIT_TYPE': _elige(['Consumer credit', 'Credit card', 'Car loan',
                               'Mortgage', 'Microloan'],
                              n, [0.73, 0.23, 0.02, 0.011, 0.009]),
        'DAYS_CREDIT_UPDATE': -RNG.integers(0, 2_900, n),
        'AMT_ANNUITY': np.where(RNG.random(n) < 0.26, RNG.lognormal(9.5, 1.0, n), np.nan),
    }
    return pd.DataFrame(d)


def construir_bureau_balance(bureau, ids_train, ids_test):
    """Reproduce la asimetria de cobertura train/test que el EDA debe detectar.

    En el conjunto real solo el 35,7 % de los creditos de los clientes de train
    tiene historial mensual, frente al 99,9 % en test. Esa diferencia de 56,81 pp
    en la cobertura por cliente es el hallazgo que el capitulo de estabilidad
    tiene que encontrar y convertir en una decision.
    """
    es_test = bureau['SK_ID_CURR'].isin(ids_test).to_numpy()
    p = np.where(es_test, 0.999, 0.357)
    tiene = RNG.random(len(bureau)) < p
    creditos = bureau.loc[tiene, 'SK_ID_BUREAU'].to_numpy()

    n_meses = RNG.integers(3, 60, len(creditos))
    bur = np.repeat(creditos, n_meses)
    meses = -np.concatenate([np.arange(k) for k in n_meses])
    n = len(bur)
    # 71,27 % de los meses son C o X; el resto reporta nivel de mora 0..5
    st = _elige(['C', 'X', '0', '1', '2', '3', '4', '5'], n,
                [0.4999, 0.2128, 0.2747, 0.0083, 0.0021, 0.0009, 0.0006, 0.0007])
    return pd.DataFrame({'SK_ID_BUREAU': bur, 'MONTHS_BALANCE': meses, 'STATUS': st})


def construir_previous(ids_todos):
    con = ids_todos[RNG.random(len(ids_todos)) < 0.946]
    n_por = RNG.poisson(4.0, len(con)) + 1
    curr = np.repeat(con, n_por)
    n = len(curr)
    solicitado = np.round(RNG.lognormal(12.5, 1.0, n), -2)
    centinela = lambda tasa: np.where(RNG.random(n) < tasa, 365_243.0,
                                      -RNG.integers(1, 2_900, n))
    return pd.DataFrame({
        'SK_ID_PREV': np.arange(1_000_000, 1_000_000 + n),
        'SK_ID_CURR': curr,
        'NAME_CONTRACT_TYPE': _elige(['Cash loans', 'Consumer loans', 'Revolving loans', 'XNA'],
                                     n, [0.44, 0.44, 0.115, 0.005]),
        'AMT_ANNUITY': np.where(RNG.random(n) < 0.78, RNG.lognormal(9.6, 1.0, n), np.nan),
        'AMT_APPLICATION': solicitado,
        'AMT_CREDIT': np.where(RNG.random(n) < 0.999, solicitado * RNG.uniform(0.8, 1.2, n), np.nan),
        'AMT_GOODS_PRICE': np.where(RNG.random(n) < 0.77, solicitado * 0.9, np.nan),
        'NAME_CASH_LOAN_PURPOSE': _elige(['XNA', 'XAP', 'Repairs', 'Other'],
                                         n, [0.55, 0.408, 0.023, 0.019]),
        'NAME_CONTRACT_STATUS': _elige(['Approved', 'Canceled', 'Refused', 'Unused offer'],
                                       n, [0.621, 0.187, 0.174, 0.018]),
        'DAYS_DECISION': -RNG.integers(1, 2_922, n),
        'NAME_PAYMENT_TYPE': _elige(['Cash through the bank', 'XNA', 'Non-cash from your account'],
                                    n, [0.62, 0.376, 0.004]),
        'CODE_REJECT_REASON': _elige(['XAP', 'HC', 'LIMIT', 'SCO', 'CLIENT'],
                                     n, [0.813, 0.098, 0.036, 0.033, 0.020]),
        'NAME_CLIENT_TYPE': _elige(['Repeater', 'New', 'Refreshed', 'XNA'],
                                   n, [0.736, 0.181, 0.082, 0.001]),
        'NAME_GOODS_CATEGORY': _elige(['XNA', 'Mobile', 'Consumer Electronics', 'Computers'],
                                      n, [0.569, 0.22, 0.12, 0.091]),
        'NAME_PORTFOLIO': _elige(['POS', 'Cash', 'XNA', 'Cards'], n, [0.42, 0.34, 0.223, 0.017]),
        'NAME_PRODUCT_TYPE': _elige(['XNA', 'x-sell', 'walk-in'], n, [0.637, 0.248, 0.115]),
        'CHANNEL_TYPE': _elige(['Credit and cash offices', 'Country-wide', 'Stone',
                                'Regional / Local', 'Contact center'],
                               n, [0.42, 0.29, 0.16, 0.08, 0.05]),
        'SELLERPLACE_AREA': np.where(RNG.random(n) < 0.3, -1, RNG.integers(0, 4_000, n)),
        'NAME_SELLER_INDUSTRY': _elige(['XNA', 'Consumer electronics', 'Connectivity'],
                                       n, [0.512, 0.27, 0.218]),
        'CNT_PAYMENT': np.where(RNG.random(n) < 0.78, RNG.integers(0, 84, n), np.nan),
        'NAME_YIELD_GROUP': _elige(['XNA', 'middle', 'high', 'low_normal', 'low_action'],
                                   n, [0.31, 0.21, 0.21, 0.19, 0.08]),
        'DAYS_FIRST_DRAWING': centinela(0.559),
        'DAYS_FIRST_DUE': centinela(0.024),
        'DAYS_LAST_DUE_1ST_VERSION': centinela(0.056),
        'DAYS_LAST_DUE': centinela(0.126),
        'DAYS_TERMINATION': centinela(0.135),
        'RATE_INTEREST_PRIMARY': np.where(RNG.random(n) < 0.004, RNG.uniform(0, 1, n), np.nan),
        'RATE_INTEREST_PRIVILEGED': np.where(RNG.random(n) < 0.004, RNG.uniform(0, 1, n), np.nan),
        'AMT_DOWN_PAYMENT': np.where(RNG.random(n) < 0.47, RNG.lognormal(9, 1.2, n), np.nan),
        'RATE_DOWN_PAYMENT': np.where(RNG.random(n) < 0.47, RNG.uniform(0, 1, n), np.nan),
        'FLAG_LAST_APPL_PER_CONTRACT': _elige(['Y', 'N'], n, [0.99, 0.01]),
        'NFLAG_LAST_APPL_IN_DAY': RNG.binomial(1, 0.99, n),
        'NFLAG_INSURED_ON_APPROVAL': np.where(RNG.random(n) < 0.78,
                                              RNG.binomial(1, 0.33, n), np.nan),
        'WEEKDAY_APPR_PROCESS_START': _elige(
            ['TUESDAY', 'WEDNESDAY', 'MONDAY', 'THURSDAY', 'FRIDAY',
             'SATURDAY', 'SUNDAY'], n),
        'HOUR_APPR_PROCESS_START': RNG.integers(0, 24, n),
        'PRODUCT_COMBINATION': _elige(
            ['Cash', 'POS household with interest', 'POS mobile with interest',
             'Cash X-Sell: middle', 'Card Street'], n),
    })


def construir_pos(prev):
    sel = prev.sample(frac=0.80, random_state=7)[['SK_ID_PREV', 'SK_ID_CURR']]
    n_meses = RNG.integers(2, 60, len(sel))
    idx = np.repeat(np.arange(len(sel)), n_meses)
    n = len(idx)
    return pd.DataFrame({
        'SK_ID_PREV': sel['SK_ID_PREV'].to_numpy()[idx],
        'SK_ID_CURR': sel['SK_ID_CURR'].to_numpy()[idx],
        'MONTHS_BALANCE': -np.concatenate([np.arange(k) for k in n_meses]),
        'CNT_INSTALMENT': np.where(RNG.random(n) < 0.9974, RNG.integers(1, 92, n), np.nan),
        'CNT_INSTALMENT_FUTURE': np.where(RNG.random(n) < 0.9974, RNG.integers(0, 85, n), np.nan),
        'NAME_CONTRACT_STATUS': _elige(['Active', 'Completed', 'Signed', 'Returned to the store'],
                                       n, [0.79, 0.19, 0.015, 0.005]),
        'SK_DPD': np.where(RNG.random(n) < 0.0295, RNG.integers(1, 400, n), 0),
        'SK_DPD_DEF': np.where(RNG.random(n) < 0.0114, RNG.integers(1, 200, n), 0),
    })


def construir_installments(prev):
    sel = prev.sample(frac=0.82, random_state=11)[['SK_ID_PREV', 'SK_ID_CURR']]
    n_cuotas = RNG.integers(2, 60, len(sel))
    idx = np.repeat(np.arange(len(sel)), n_cuotas)
    n = len(idx)
    exigido = np.round(RNG.lognormal(9.3, 1.0, n), -1)
    vence = -RNG.integers(1, 2_922, n)
    # 8,43 % se paga con retraso y 8,90 % de forma parcial
    retraso = np.where(RNG.random(n) < 0.0843, RNG.integers(1, 120, n),
                       -RNG.integers(0, 30, n))
    return pd.DataFrame({
        'SK_ID_PREV': sel['SK_ID_PREV'].to_numpy()[idx],
        'SK_ID_CURR': sel['SK_ID_CURR'].to_numpy()[idx],
        'NUM_INSTALMENT_VERSION': RNG.integers(0, 4, n).astype('float64'),
        'NUM_INSTALMENT_NUMBER': np.concatenate([np.arange(1, k + 1) for k in n_cuotas]),
        'DAYS_INSTALMENT': vence.astype('float64'),
        'DAYS_ENTRY_PAYMENT': np.where(RNG.random(n) < 0.9998, vence + retraso, np.nan),
        'AMT_INSTALMENT': exigido,
        'AMT_PAYMENT': np.where(RNG.random(n) < 0.089, exigido * RNG.uniform(0.1, 0.95, n),
                                exigido).astype('float64'),
    })


def construir_credit_card(prev):
    sel = prev[prev['NAME_CONTRACT_TYPE'] == 'Revolving loans'][['SK_ID_PREV', 'SK_ID_CURR']]
    sel = sel.sample(frac=0.85, random_state=13)
    n_meses = RNG.integers(2, 60, len(sel))
    idx = np.repeat(np.arange(len(sel)), n_meses)
    n = len(idx)
    limite = np.round(RNG.choice([0, 45_000, 135_000, 270_000, 450_000], n), -2).astype('float64')
    saldo = np.clip(limite * RNG.uniform(0, 1.3, n), 0, None)
    falta = RNG.random(n) < 0.1952
    def con_falta(v, m=falta):
        v = v.astype('float64').copy()
        v[m] = np.nan
        return v
    return pd.DataFrame({
        'SK_ID_PREV': sel['SK_ID_PREV'].to_numpy()[idx],
        'SK_ID_CURR': sel['SK_ID_CURR'].to_numpy()[idx],
        'MONTHS_BALANCE': -np.concatenate([np.arange(k) for k in n_meses]),
        'AMT_BALANCE': saldo,
        'AMT_CREDIT_LIMIT_ACTUAL': limite,
        'AMT_DRAWINGS_ATM_CURRENT': con_falta(RNG.choice([0, 9_000, 45_000], n)),
        'AMT_DRAWINGS_CURRENT': RNG.choice([0.0, 4_500.0, 22_500.0], n),
        'AMT_DRAWINGS_OTHER_CURRENT': con_falta(np.zeros(n)),
        'AMT_DRAWINGS_POS_CURRENT': con_falta(RNG.choice([0, 3_000, 15_000], n)),
        'AMT_INST_MIN_REGULARITY': con_falta(saldo * 0.05),
        'AMT_PAYMENT_CURRENT': con_falta(saldo * RNG.uniform(0, 0.3, n), RNG.random(n) < 0.20),
        'AMT_PAYMENT_TOTAL_CURRENT': saldo * RNG.uniform(0, 0.3, n),
        'AMT_RECEIVABLE_PRINCIPAL': saldo * 0.95,
        'AMT_RECIVABLE': saldo * 0.98,
        'AMT_TOTAL_RECEIVABLE': saldo * 0.98,
        'CNT_DRAWINGS_ATM_CURRENT': con_falta(RNG.poisson(0.3, n)),
        'CNT_DRAWINGS_CURRENT': RNG.poisson(0.5, n).astype('float64'),
        'CNT_DRAWINGS_OTHER_CURRENT': con_falta(np.zeros(n)),
        'CNT_DRAWINGS_POS_CURRENT': con_falta(RNG.poisson(0.4, n)),
        'CNT_INSTALMENT_MATURE_CUM': con_falta(RNG.integers(0, 60, n)),
        'NAME_CONTRACT_STATUS': _elige(['Active', 'Completed', 'Signed'], n, [0.90, 0.09, 0.01]),
        'SK_DPD': np.where(RNG.random(n) < 0.01, RNG.integers(1, 300, n), 0),
        'SK_DPD_DEF': np.where(RNG.random(n) < 0.005, RNG.integers(1, 150, n), 0),
    })


def main(destino):
    os.makedirs(destino, exist_ok=True)
    ids_train = np.arange(100_001, 100_001 + N_TRAIN)
    ids_test = np.arange(100_001 + N_TRAIN, 100_001 + N_TRAIN + N_TEST)
    ids_todos = np.concatenate([ids_train, ids_test])

    tablas = {}
    tablas['application_train'] = construir_application(ids_train, True)
    tablas['application_test'] = construir_application(ids_test, False)
    tablas['bureau'] = construir_bureau(ids_todos)
    tablas['bureau_balance'] = construir_bureau_balance(tablas['bureau'], ids_train, ids_test)
    tablas['previous_application'] = construir_previous(ids_todos)
    tablas['POS_CASH_balance'] = construir_pos(tablas['previous_application'])
    tablas['installments_payments'] = construir_installments(tablas['previous_application'])
    tablas['credit_card_balance'] = construir_credit_card(tablas['previous_application'])

    print(f'Fixture sintetico en {destino}\n' + '-' * 58)
    for nombre, df in tablas.items():
        ruta = os.path.join(destino, f'{nombre}.csv')
        df.to_csv(ruta, index=False)
        print(f'  {nombre:24s} {len(df):>9,} x {df.shape[1]:>3}')
    print('-' * 58)
    print('NO son datos reales: solo replican el esquema para probar el notebook.')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'datos_fixture')
