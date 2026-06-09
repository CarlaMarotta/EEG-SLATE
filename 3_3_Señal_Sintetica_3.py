
'''
OBJETIVO => generar un segmento que contenga una señal que resulte de 
la suma de una señal con un ERP solamente y otra señal con valores aleatorios
creados a partir de la distribución normal. 
La idea es poder generar varios segmentos en los que el ERP esté ubicado en distintos momento de tiempo.

Estos segmentos serán utilizados para testear el funcionamiento del algoritmo de Juliana.

'''
#%%
#LIBRERÍAS Y FUNCIONES
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

from a_mis_funciones import generar_segmento_con_erp_personalizado 
from a_mis_funciones import generate_signal



#%%
# Parámetros comunes
fs = 250       # frecuencia de muestreo
duration = 2.0 # segundos

# --- Generar la señal con ERP ---
segmento_erp, tiempo_erp, _ = generar_segmento_con_erp_personalizado(
    duracion_segmento=duration,
    frecuencia_muestreo=fs,
    inicio_erp_segundos=1.5,   # inicio del ERP en ms
    ruido_std=0.0,             # no se usa
    erp_n200_amp=-10.0,   #-10.0
    erp_p300_amp=12.0,    # 12.0
    erp_n200_time=0.2,
    erp_p300_time=0.3,
    erp_n200_width=0.02, #0.02
    erp_p300_width=0.04  #0.04
)

# --- Generar la señal aleatoria ---
tiempo_random, signal_random = generate_signal(
    fs=fs,
    duration=duration,
    mu1=0.0,
    mu2=5.0,
    sigma=3.0,
    n_partes=1
)

# --- Sumar ambas señales ---
# Aseguramos que tengan la misma longitud
min_len = min(len(segmento_erp), len(signal_random))
signal_sum = segmento_erp[:min_len] + signal_random[:min_len]
tiempo = tiempo_erp[:min_len]   # usamos el vector de tiempo del ERP


# --- Graficar ---
plt.figure(figsize=(10,5))
#plt.plot(tiempo, segmento_erp[:min_len], label="Señal ERP", alpha=0.7)
#plt.plot(tiempo_random[:min_len], signal_random[:min_len], label="Señal Aleatoria", alpha=0.7)
plt.plot(tiempo, signal_sum, label="Suma de señales", linewidth=2, color="black")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.title("Suma de señal ERP + señal aleatoria (1.5 segundos)")
plt.legend()
plt.grid(True)
plt.show()


#Guardar Archivo csv

# Crear índice de 1 a N
indices = np.arange(1, len(signal_sum)+1)

# Crear DataFrame
df_sum = pd.DataFrame({
    "Index": indices,
    "amplitude": signal_sum
})

# Carpeta de guardado
carpeta_guardado = "Rdos_señal_sintetica_3"
if not os.path.exists(carpeta_guardado):
    os.makedirs(carpeta_guardado)

# Guardar en CSV
nombre_archivo = os.path.join(carpeta_guardado, "signal_sum_1500.csv")
df_sum.to_csv(nombre_archivo, index=False)

print(f"Señal sumada guardada en: {nombre_archivo}")


#***********************************************************************
#solo para graficar el ERP que se va a incorporar en la señal

# %%

def graficar_erp(fs, n200_amp, p300_amp,
               n200_time, p300_time,
               n200_width, p300_width):
    t = np.linspace(0, 1, fs)
    n200 = n200_amp * np.exp(-((t - n200_time) ** 2) / (2 * (n200_width ** 2)))
    p300 = p300_amp * np.exp(-((t - p300_time) ** 2) / (2 * (p300_width ** 2)))
    return t, n200 + p300, n200, p300



t, erp, n200, p300 = graficar_erp(
    fs=250,
    n200_amp=-10,
    p300_amp=12,
    n200_time=0.2,
    p300_time=0.3,
    n200_width=0.02,
    p300_width=0.04
)

plt.figure(figsize=(8, 4))
plt.plot(t, erp, label='ERP total', linewidth=2)
plt.plot(t, n200, '--', label='N200')
plt.plot(t, p300, '--', label='P300')
plt.axvline(0.2, color='gray', linestyle=':')
plt.axvline(0.3, color='gray', linestyle=':')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.title('ERP simulado (N200 + P300)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# %%
