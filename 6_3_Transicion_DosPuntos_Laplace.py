'''
OBJETIVO: buscar dos puntos de transición utilizando la metodología de Juliana a partir de 
la distribución de Laplace sin utilizar ventanas.
IMPORTANTE!!! => HAY QUE AGREGAR EL CÁLCULO DEL PICO MÁXIMO DE LOS PROMEDIOS PARA PODER HACER COMPARACIONES ENTRE RESULTADOS
'''



#%%
#LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#FUNCIONES
from a_mis_funciones import encontrar_puntos_cambio_optimizada_por_refinamiento_laplace_fast
from a_mis_funciones import estandarizar_segmento


#%%
#Levanto el segmento 
directorio_entrada = r'3_Rdos_señal_sintetica_2/signal_6.csv'

frecuencia=250
segmento = pd.read_csv(directorio_entrada)#, header=None)
segmento=segmento['amplitude'].values
print(f"Número de muestras: {len(segmento)}")

#Grafico segmento levantado
intervalo_muestras=20

plt.figure(figsize=(10, 6))
plt.plot(segmento, label='Señal')
plt.title("Señal Original")
plt.xlabel("Muestras")
plt.ylabel("Valor")

for i in range(0, len(segmento), intervalo_muestras):
    plt.axvline(x=i, color='gray', linestyle=':', linewidth=0.7) # <--- Nuevo: líneas punteadas

plt.legend()
plt.show()

# Estandarizar segmento
segmento=estandarizar_segmento(segmento)

#Grafico segmento
intervalo_muestras=20

plt.figure(figsize=(10, 6))
plt.plot(segmento, label='Señal')
plt.title("Señal Estandarizada")
plt.xlabel("Muestras")
plt.ylabel("Valor")

for i in range(0, len(segmento), intervalo_muestras):
    plt.axvline(x=i, color='gray', linestyle=':', linewidth=0.7) # <--- Nuevo: líneas punteadas

plt.legend()
plt.show()


# Encontrar el punto de transición usando Distribución de Laplace
paso_inicial=10
intervalo_muestras=50

punto_transicion = encontrar_puntos_cambio_optimizada_por_refinamiento_laplace_fast(segmento, paso_inicial, intervalo_muestras)
print(f"Punto de Transición = {punto_transicion}")  

# --- Graficar señal + dos puntos de transición ---
# Se asume que la función devuelve un par (k1, k2)
k1, k2 = sorted(punto_transicion)  # ordena por seguridad

plt.figure(figsize=(10, 6))
plt.plot(segmento, label='Señal')
plt.title("Señal estandarizada con dos puntos de transición detectados (Distribución de Laplace)")
plt.xlabel("Muestras")
plt.ylabel("Valor")

# Líneas verticales punteadas
plt.axvline(x=k1, color='black', linestyle='--', linewidth=1.5, label='Transición estimada')
plt.axvline(x=k2, color='black', linestyle='--', linewidth=1.5)

# Etiquetas dentro del gráfico
ymin, ymax = plt.ylim()
for k in [k1, k2]:
    plt.text(
        k + 2,
        ymax - 0.05 * (ymax - ymin),
        f"k={k}",
        rotation=90,
        va='top',
        ha='left',
        fontsize=10,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.7)
    )

plt.legend()
plt.tight_layout()
plt.show()


# %%
