'''
OBJETIVO => probar una adaptación del algoritmo de detección de bordes con Distribución Normal

La adaptación implica no hacer la división del segmento en ventanas ni la identificación de las dos 
ventanas consecutivas en las que varían los parámetros, sino aplicar directamente la función de máxima verosimilitud
a la totalidad de la información del segmento.

IMPORTANTE => está simplificado => no hay filtros ni transformación de los datos ya que
se toma una base sintética creada especialmente para esta prueba

Cambiar el nombre del archivo con la señal que se quiere levantar

'''

#%%
#LIBRERÍAS
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
import os

#FUNCIONES
#from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_v2
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_fast
from a_mis_funciones import estandarizar_segmento

#%%
#Levanto el segmento 
directorio_entrada= r'3_Rdos_señal_sintetica_2/signal_6.csv'
frecuencia=250
segmento = pd.read_csv(directorio_entrada)#, header=None)
segmento=segmento['amplitude'].values
print(f"Número de muestras: {len(segmento)}")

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

# Encontrar el punto de transición usando Distribución Normal
#punto_transicion = encontrar_punto_cambio_verosimilitud_normal_v2(segmento)
punto_transicion = encontrar_punto_cambio_verosimilitud_normal_fast(segmento, min_size=10, eps_var=1e-12, graficar=True)
print(f"Punto de Transición = {punto_transicion}")  



# %%
