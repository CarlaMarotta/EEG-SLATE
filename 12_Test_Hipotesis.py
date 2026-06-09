
'''
Test de hipótesis para experimento P300 Speller con información real

Las columnas son las siguientes:
Sin_Alineación
Normal_un_punto_g
Normal_dos_puntos_g
Gamma_un_punto_g
Gamma_dos_puntos_g
Normal_un_punto_R
Normal_dos_puntos_r
Gamma_un_punto_r
Gamma_dos_puntos_r




'''

#%%
import pandas as pd
import numpy as np
import scipy.io
import os
from scipy.stats import friedmanchisquare, wilcoxon


#%%
# =========================================================
# LEER ARCHIVO
# =========================================================

archivo = "24_Rdos_Speller_Real/Resultados_character_accuracy.xlsx"

df = pd.read_excel(archivo)

# =========================================================
# COLUMNAS
# =========================================================

sin_alinear = df["Sin_Alinear"]

n_1p_g = df["Normal_un_punto_g"]
g_1p_g = df["Gamma_un_punto_g"]

n_2p_g = df["Normal_dos_puntos_g"]
g_2p_g = df["Gamma_dos_puntos_g"]

n_1p_r = df["Normal_un_punto_R"]
g_1p_r = df["Gamma_un_punto_r"]

n_2p_r = df["Normal_dos_puntos_r"]
g_2p_r = df["Gamma_dos_puntos_r"]


#%%
# =========================================================
# FRIEDMAN
# =========================================================

# H0: todos los métodos presentan resultados equivalentes

# Sin alinear vs segmento global
stat_friedman, p_friedman = friedmanchisquare(
    sin_alinear,
    n_1p_g,
    g_1p_g,
    n_2p_g,
    g_2p_g
)

print("=== TEST DE FRIEDMAN GLOBAL===")
print(f"Estadístico: {stat_friedman:.4f}")
print(f"p-value: {p_friedman:.6f}")


# H0: todos los métodos presentan resultados equivalentes
stat_friedman, p_friedman = friedmanchisquare(
    sin_alinear,
    n_1p_r,
    g_1p_r,
    n_2p_r,
    g_2p_r
)
print("=== TEST DE FRIEDMAN REDUCIDO===")
print(f"Estadístico: {stat_friedman:.4f}")
print(f"p-value: {p_friedman:.6f}")


stat_friedman, p_friedman = friedmanchisquare(
    sin_alinear,
    n_1p_r,
    g_1p_r,
)

print("=== TEST DE FRIEDMAN REDUCIDO UN PUNTO===")
print(f"Estadístico: {stat_friedman:.4f}")
print(f"p-value: {p_friedman:.6f}")

# H0: todos los métodos presentan resultados equivalentes
stat_friedman, p_friedman = friedmanchisquare(
    sin_alinear,
    n_2p_r,
    g_2p_r
)
print("=== TEST DE FRIEDMAN REDUCIDO DOS PUNTOS===")
print(f"Estadístico: {stat_friedman:.4f}")
print(f"p-value: {p_friedman:.6f}")

# H0: todos los métodos presentan resultados equivalentes
stat_friedman, p_friedman = friedmanchisquare(
    n_1p_r,
    g_1p_r,
    n_2p_r,
    g_2p_r
)
print("=== TEST DE FRIEDMAN REDUCIDO solo entre métodos alineados===")
print(f"Estadístico: {stat_friedman:.4f}")
print(f"p-value: {p_friedman:.6f}")


'''
si p< 0.05 => hay diferencias significativas entre métodos
'''

#%%
# =========================================================
# MEDIAS
# =========================================================

media_sin = np.mean(sin_alinear)
media_n1p_g = np.mean(n_1p_g)
media_n2p_g = np.mean(n_2p_g)
media_g1p_g = np.mean(g_1p_g)
media_g2p_g = np.mean(g_2p_g)
media_n1p_r = np.mean(n_1p_r)
media_n2p_r = np.mean(n_2p_r)
media_g1p_r = np.mean(g_1p_r)
media_g2p_r = np.mean(g_2p_r)



print("=== MEDIAS ===")
print(f"Sin alineación: {media_sin:.4f}")

print(f"Normal 1 punto global: {media_n1p_g:.4f}")
print(f"Normal 2 puntos global: {media_n2p_g:.4f}")

print(f"Gamma 1 punto global: {media_g1p_g:.4f}")
print(f"Gamma 2 puntos global: {media_g2p_g:.4f}")

print(f"Normal 1 punto reducido: {media_n1p_r:.4f}")
print(f"Normal 2 puntos reducido: {media_n2p_r:.4f}")

print(f"Gamma 1 punto reducido: {media_g1p_r:.4f}")
print(f"Gamma 2 puntos reducido: {media_g2p_r:.4f}")

#%%
# =========================================================
# DIFERENCIA PROMEDIO
# =========================================================

metodo_1=sin_alinear
metodo_2=n_1p_g

dif = sin_alinear-n_1p_g  

media_dif = np.mean(dif)

print("\n=== DIFERENCIA PROMEDIO ===")
print(f"Diferencia promedio: {media_dif:.4f}")


#%%
# =========================================================
# WILCOXON
# =========================================================

stat, p = wilcoxon(
    g_1p_r,
    g_2p_r
)

print("\n=== TEST DE WILCOXON ===")
print(f"Estadístico: {stat:.4f}")
print(f"p-value: {p:.6f}")
# %%
