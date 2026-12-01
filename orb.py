import numpy as np
import pandas as pd
from datetime import time as hora_t

PUNTO_USD = 2.0        # valor del punto de MNQ por contrato
COSTE_LADO_USD = 0.60  # comision 0,25 + tasa CME 0,35 por lado (cifras de IBKR segun Perplexity)


OBJETIVO_R = 3.0        # objetivo en multiplos de R
TRAILING_VELAS = 3      # tras 1,5R el stop sigue al maximo/minimo de las ultimas N velas (None = sin trailing)
TRAILING_ATR = 0.1      # holgura del trailing en multiplos del ATR(14) de 15m


def agregar_15m(m1):
    # m1: velas de 1 minuto con columnas open, high, low, close e indice de tiempo
    v = m1.resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
    return v.dropna()


def buscar_entrada(sesion, ema_sesion, r_alto, r_bajo):
    # primera vela cuyo cierre rompe el rango a favor de la EMA. Devuelve (posicion, hora, lado, entrada, stop, R) o None
    for i, (t, v) in enumerate(sesion.iterrows()):
        c = v["close"]
        e = ema_sesion.loc[t]
        if np.isnan(e):
            continue
        if c > r_alto and c > e:
            lado = 1
        elif c < r_bajo and c < e:
            lado = -1
        else:
            continue
        stop = v["low"] if lado == 1 else v["high"]
        R = abs(c - stop)
        if R == 0:
            continue
        return i, t, lado, c, stop, R
    return None


def buscar_salida(posteriores, lado, stop, objetivo):
    # devuelve (precio, motivo) o None si todavia no se toco ni el stop ni el objetivo
    for _, v in posteriores.iterrows():
        if lado == 1:
            if v["low"] <= stop:        # si toca stop y objetivo en la misma vela, cuenta el stop
                return stop, "stop"
            if v["high"] >= objetivo:
                return objetivo, "objetivo"
        else:
            if v["high"] >= stop:
                return stop, "stop"
            if v["low"] <= objetivo:
                return objetivo, "objetivo"
    return None


def calcular_atr(df, n=14):
    # ATR(14): media de los 14 ultimos rangos verdaderos
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def seguir_posicion(posteriores, lado, stop, objetivo, entrada, R, atr_post,
                    trailing_velas=TRAILING_VELAS, trailing_atr=TRAILING_ATR):
    # como buscar_salida, pero tras tocar 1,5R el stop sube (largo) o baja (corto) siguiendo las ultimas N velas.
    # El nuevo stop vale desde la vela siguiente. Devuelve ((precio, motivo) o None, stop_actual)
    stop_act, toco_15 = stop, False
    r15 = entrada + lado * 1.5 * R
    alto, bajo = posteriores["high"].to_numpy(), posteriores["low"].to_numpy()
    for j in range(len(posteriores)):
        if lado == 1:
            if bajo[j] <= stop_act:       # si toca stop y objetivo en la misma vela, cuenta el stop
                return (stop_act, "stop" if stop_act == stop else "protegido"), stop_act
            if alto[j] >= objetivo:
                return (objetivo, "objetivo"), stop_act
            toco_15 = toco_15 or alto[j] >= r15
        else:
            if alto[j] >= stop_act:
                return (stop_act, "stop" if stop_act == stop else "protegido"), stop_act
            if bajo[j] <= objetivo:
                return (objetivo, "objetivo"), stop_act
            toco_15 = toco_15 or bajo[j] <= r15
        if trailing_velas and toco_15 and not np.isnan(atr_post[j]):
            k0 = max(j - trailing_velas + 1, 0)
            if lado == 1:
                stop_act = max(stop_act, alto[k0:j + 1].max() - trailing_atr * atr_post[j])
            else:
                stop_act = min(stop_act, bajo[k0:j + 1].min() + trailing_atr * atr_post[j])
    return None, stop_act


def operaciones_orb(df, objetivo_r=OBJETIVO_R, slippage_puntos=0.0, ema_span=200,
                    trailing_velas=TRAILING_VELAS, trailing_atr=TRAILING_ATR):
    # df: velas de 15m con indice con zona horaria America/New_York
    atr = calcular_atr(df)
    ema = df["close"].ewm(span=ema_span, adjust=False, min_periods=ema_span).mean()
    filas = []
    for dia, d in df.groupby(df.index.date):
        rango = d.between_time("09:15", "09:15")   # la vela que va de 9:15 a 9:30
        if len(rango) != 1:
            continue
        r_alto, r_bajo = rango["high"].iloc[0], rango["low"].iloc[0]
        sesion = d.between_time("09:30", "15:45")  # velas que empiezan entre las 9:30 y las 15:45
        if sesion.empty:
            continue
        hallada = buscar_entrada(sesion, ema.reindex(sesion.index), r_alto, r_bajo)
        if hallada is None:
            continue
        i, _, lado, px, stop, R = hallada
        objetivo = px + lado * objetivo_r * R
        res, _ = seguir_posicion(sesion.iloc[i + 1:], lado, stop, objetivo, px, R,
                                 atr.reindex(sesion.index).to_numpy()[i + 1:], trailing_velas, trailing_atr)
        salida, motivo = res if res is not None else (sesion["close"].iloc[-1], "fin_sesion")
        entrada_ef = px + lado * slippage_puntos
        salida_ef = salida - lado * slippage_puntos
        pnl_pts = lado * (salida_ef - entrada_ef)
        filas.append({
            "fecha": dia, "lado": lado, "entrada": px, "stop": stop, "objetivo": objetivo,
            "salida": salida, "motivo": motivo, "R_puntos": R, "pnl_puntos": pnl_pts,
            "neto_usd": pnl_pts * PUNTO_USD - 2 * COSTE_LADO_USD, "r_multiple": pnl_pts / R,
        })
    return pd.DataFrame(filas)


def evaluar_hoy(df, ahora, objetivo_r=OBJETIVO_R, ema_span=200,
                trailing_velas=TRAILING_VELAS, trailing_atr=TRAILING_ATR):
    # df: velas de 15m ya cerradas (indice America/New_York); ahora: hora actual de Nueva York
    ema = df["close"].ewm(span=ema_span, adjust=False, min_periods=ema_span).mean()
    out = {"ultima_vela": df.index[-1], "ultimo_cierre": df["close"].iloc[-1], "ema": ema.iloc[-1]}
    d = df[df.index.date == ahora.date()]
    if d.empty:
        out["estado"] = "SIN_DATOS_HOY"
        return out
    rango = d.between_time("09:15", "09:15")
    if len(rango) != 1:
        out["estado"] = "RANGO_PENDIENTE" if ahora.time() < hora_t(9, 30) else "SIN_VELA_RANGO"
        return out
    r_alto, r_bajo = rango["high"].iloc[0], rango["low"].iloc[0]
    out.update(r_alto=r_alto, r_bajo=r_bajo)
    terminada = d.index[-1].time() >= hora_t(15, 45)   # ya esta cerrada la ultima vela de la sesion
    sesion = d.between_time("09:30", "15:45")
    hallada = buscar_entrada(sesion, ema.reindex(sesion.index), r_alto, r_bajo) if not sesion.empty else None
    if hallada is None:
        out["estado"] = "SESION_TERMINADA_SIN_ENTRADA" if terminada else "SIN_ENTRADA"
        return out
    i, t, lado, px, stop, R = hallada
    objetivo = px + lado * objetivo_r * R
    out.update(hora_entrada=t, lado=lado, entrada=px, stop=stop, objetivo=objetivo, R=R)
    atr_s = calcular_atr(df).reindex(sesion.index).to_numpy()
    res, stop_act = seguir_posicion(sesion.iloc[i + 1:], lado, stop, objetivo, px, R,
                                    atr_s[i + 1:], trailing_velas, trailing_atr)
    out["stop_actual"] = stop_act
    if res is not None:
        out["estado"] = "CERRADA"
        out["salida"], out["motivo"] = res
    elif terminada:
        out["estado"] = "CERRADA"
        out["salida"], out["motivo"] = sesion["close"].iloc[-1], "fin_sesion"
    else:
        out["estado"] = "ENTRADA_AHORA" if t == d.index[-1] else "ABIERTA"
    return out


def resumen(t):
    if t.empty:
        return {"operaciones": 0}
    gan = t["neto_usd"] > 0
    pos = t.loc[gan, "neto_usd"].sum()
    neg = -t.loc[~gan, "neto_usd"].sum()
    equity = t["neto_usd"].cumsum()
    return {
        "operaciones": len(t),
        "largos": int((t["lado"] == 1).sum()),
        "cortos": int((t["lado"] == -1).sum()),
        "ganadoras_%": 100 * gan.mean(),
        "objetivo_%": 100 * (t["motivo"] == "objetivo").mean(),
        "stop_%": 100 * (t["motivo"] == "stop").mean(),
        "fin_sesion_%": 100 * (t["motivo"] == "fin_sesion").mean(),
        "r_medio": t["r_multiple"].mean(),
        "neto_usd_total": t["neto_usd"].sum(),
        "neto_usd_por_operacion": t["neto_usd"].mean(),
        "factor_beneficio": pos / neg if neg > 0 else float("inf"),
        "drawdown_max_usd": (equity - equity.cummax()).min(),
    }
