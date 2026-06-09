'''
OBJETIVO => generar un segmento que contenga una señal que resulte de 
la suma de una señal con un ERP solamente y otra señal con valores aleatorios
creados a partir de la distribución normal. 
La idea es poder generar varios segmentos en los que el ERP esté ubicado en distintos momento de tiempo.

Estos segmentos serán utilizados para testear el funcionamiento del algoritmo de Juliana.

IMPORTANTE!!! la diferencia con el el script anterior es que en este caso se corta la señal al
finalizar el ERP
'''
#%%
#LIBRERÍAS Y FUNCIONES
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

from a_mis_funciones import generate_signal
from a_mis_funciones import create_erp1

#%%
# Parámetros comunes
fs = 250       # frecuencia de muestreo
inicio_erp_segundos= 1.5  #inicio del ERP



# --- Generar el segmento que contiene solo el ERP ---
erp_generado = create_erp1(
    fs=fs,
    n200_amp=-10.0,
    p300_amp=12.0,
    n200_time=0.2,
    p300_time=0.3,
    n200_width=0.02,
    p300_width=0.04
)

# --- Duración total necesaria ---
# La duración total es el tiempo hasta el inicio del ERP más la duración del ERP real
duracion_total_segundos = inicio_erp_segundos + (len(erp_generado) / fs)
puntos_totales = int(duracion_total_segundos * fs)
print(f"Duración total de la señal: {duracion_total_segundos} segundos.")
print(f"Número total de muestras: {puntos_totales}")

# --- Generar la señal aleatoria ---
tiempo, signal_total = generate_signal(
    fs=fs,
    duration=duracion_total_segundos,
    mu1=0.0,
    mu2=5.0,
    sigma=3.0,
    n_partes=1
)

# --- 4. Insertar el ERP en la señal total ---
idx_inicio_erp = int(inicio_erp_segundos * fs)
signal_total[idx_inicio_erp:idx_inicio_erp + len(erp_generado)] += erp_generado


# --- Graficar ---
plt.figure(figsize=(10,5))
plt.plot(tiempo, signal_total, label="Señal con ERP + Ruido", linewidth=2, color="black")
plt.axvline(x=inicio_erp_segundos, color='r', linestyle='--', label=f"Inicio del ERP ({inicio_erp_segundos}s)")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.title("Señal generada que finaliza con el ERP")
plt.legend()
plt.grid(True)
plt.show()






#Guardar Archivo csv

# Crear índice de 1 a N
indices = np.arange(1, len(signal_total)+1)

# Crear DataFrame
df_sum = pd.DataFrame({
    "Index": indices,
    "amplitude": signal_total
})

# Carpeta de guardado
carpeta_guardado = "Rdos_señal_sintetica_4"
if not os.path.exists(carpeta_guardado):
    os.makedirs(carpeta_guardado)

# Guardar en CSV
nombre_archivo = os.path.join(carpeta_guardado, "signal_sum_1500.csv")
df_sum.to_csv(nombre_archivo, index=False)

print(f"Señal sumada guardada en: {nombre_archivo}")

# %%
