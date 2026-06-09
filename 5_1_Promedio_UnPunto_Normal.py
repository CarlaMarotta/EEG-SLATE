'''
OBJETIVO => prueba de alineación de ERPs artificiales en señales EEG a partir del algoritmo de Juliana 
sin uso de ventanas, con la distribución Normal.

IMPORTANTE!!! => HAY QUE AGREGAR EL CÁLCULO DEL PICO MÁXIMO DE LOS PROMEDIOS PARA PODER HACER COMPARACIONES ENTRE RESULTADOS

'''

#%%
#LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

#from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_v2
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_fast
from a_mis_funciones import estandarizar_segmento


#%%
#FUNCIONES

# --- Función para identificar el punto de alineación en un *único* segmento ---
def identificar_punto_alineacion_erp(segmento_data):
    """
    Identifica el punto de alineación del ERP en un segmento de datos correspondiente al tamaño de la ventana.

    Parameters:
    segmento_data (pd.DataFrame o np.array): El segmento de EEG a analizar.
    debug_plot (bool): Si es True, muestra un gráfico de depuración.

    Returns:
    int: El índice (número de muestra) donde se detecta el punto de cambio.
    """
    '''
    # Asegurarse de que el segmento sea un array NumPy 1D
    if isinstance(segmento_data, pd.DataFrame):
        segmento_data = segmento_data.iloc[:, 0].values
    elif isinstance(segmento_data, pd.Series):
        segmento_data = segmento_data.values
    '''
           
    
    # Estandarizar el segmento
    segmento = estandarizar_segmento(segmento_data) # estandarizar_segmento espera un array o DataFrame
    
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
    
    return punto_transicion

def to_1d_array(x):
    """Devuelve un np.ndarray 1D a partir de Series/DataFrame/array/list."""
    if isinstance(x, pd.Series):
        return x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        # última columna por si hay tiempo + amplitud
        return x.iloc[:, -1].to_numpy()
    else:
        return np.asarray(x).reshape(-1)


#%%
# --- CONFIGURACIÓN GLOBAL ---
#CARPETA_SEGMENTOS = 'Rdos_señal_sintetica_3' # Carpeta donde están los archivos CSV con el segmento de la señal sintética
CARPETA_SEGMENTOS = r'6_Rdos_Señal_PseudoReal_1\Filtradas\Size_1' # Carpeta donde están los archivos CSV con el segmento de la señal pseudosintética
FRECUENCIA_MUESTREO = 250 # Fs en Hz
LONGITUD_SEGMENTO_MUESTRAS = 500  #número de muestras de cada segmentos => todos tienen misma longitud

#%%
# --- Paso 1: Cargar todos los segmentos y calcular sus puntos de alineación ---
segmentos_erp = []
puntos_final_erp = []
nombres_archivos_csv = sorted([f for f in os.listdir(CARPETA_SEGMENTOS) if f.endswith('.csv')])
print(nombres_archivos_csv)


if not nombres_archivos_csv:
    print(f"Error: No se encontraron archivos CSV en la carpeta '{CARPETA_SEGMENTOS}'.")
    print("Asegúrate de que la ruta sea correcta y los archivos estén allí.")
    exit() # Salir si no hay archivos

print(f"Encontrados {len(nombres_archivos_csv)} archivos CSV en '{CARPETA_SEGMENTOS}'.")

#%%
for i, nombre_archivo in enumerate(nombres_archivos_csv):
    ruta_completa = os.path.join(CARPETA_SEGMENTOS, nombre_archivo)
    print(ruta_completa)
    try:
        segmento_actual = pd.read_csv(ruta_completa)#, header=None)
        segmento_actual=segmento_actual['amplitude']
        segmentos_erp.append(segmento_actual)
        
        # activar debug_plot = True si se quiere ver el proceso en cada segmento.
        punto_alineacion = identificar_punto_alineacion_erp(segmento_actual)
        puntos_final_erp.append(punto_alineacion)
        
        print(f"'{nombre_archivo}': Punto de alineación detectado = {punto_alineacion}")

    except Exception as e:
        print(f"Error al cargar o procesar '{nombre_archivo}': {e}")

num_segmentos = len(segmentos_erp)
if num_segmentos == 0:
    print("No se pudieron cargar segmentos válidos. Saliendo.")
    exit()


#%%
# Asegurar que los puntos de alineación estén dentro de los límites del segmento
puntos_final_erp = [min(p, LONGITUD_SEGMENTO_MUESTRAS - 1) for p in puntos_final_erp]

print(f"\n--- Resumen ---")
print(f"Se procesaron {num_segmentos} segmentos.")
print(f"Puntos de finalización del ERP calculados: {puntos_final_erp}")

#%%
# Guardar los puntos de alineación en un CSV
df_puntos_alineacion = pd.DataFrame({
    'Nombre_Archivo': nombres_archivos_csv,
    'Punto_Alineacion_Muestra': puntos_final_erp
})


OUTDIR = r'10_Rdos_alineacion_UnPunto\2_PseudoReal\1_ERP_1\1_Normal'
os.makedirs(OUTDIR, exist_ok=True)

nombre_archivo_puntos = r'10_Rdos_alineacion_UnPunto\2_PseudoReal\1_ERP_1\1_Normal/puntos_alineacion_erp.csv'
df_puntos_alineacion.to_csv(nombre_archivo_puntos, index=False)
print(f"Puntos de alineación guardados en '{nombre_archivo_puntos}'.")


#%% Promedio de segmentos (sin alinear)

# 1) Convertir a vectores 1D
segmentos_vectorizados = [to_1d_array(s) for s in segmentos_erp]

#Encontrar la longitud máxima para construir la matriz
max_len = max(len(s) for s in segmentos_vectorizados)
num_segmentos = len(segmentos_vectorizados)

# 2) Construir la matriz común con NaN para padding
# Esta matriz servirá tanto para el promedio sin alinear como para el alineado
mat_sin_alinear = np.full((num_segmentos, max_len), np.nan, dtype=float)

for i, segmento in enumerate(segmentos_vectorizados):
    mat_sin_alinear[i, :len(segmento)] = segmento

# 3) Promedio y estadísticos ignorando NaN
promedio = np.nanmean(mat_sin_alinear, axis=0)
desvio = np.nanstd(mat_sin_alinear, axis=0, ddof=1)
sem = desvio / np.sqrt(np.sum(~np.isnan(mat_sin_alinear), axis=0)) # SEM ajustado por # de muestras

# importante!!! habría que agregar que se muestre el resultado del valor máximo para tener el valor del pico y comparar con otros casos

# 4) Guardar promedio
path_prom = os.path.join(OUTDIR, 'promedio_segmentos_sin_alinear.csv')
pd.DataFrame({'promedio': promedio}).to_csv(path_prom, index=False)
print(f"Promedio sin alinear guardado en '{path_prom}'.")

# 5) Plot del promedio
plt.figure(figsize=(10, 5))
plt.plot(promedio, label='Promedio')
plt.fill_between(np.arange(promedio.size), promedio - sem, promedio + sem, alpha=0.2, label='±SEM')
plt.title('Promedio de segmentos (sin alinear)')
plt.xlabel('Muestras')
plt.ylabel('Amplitud (uV)')
plt.legend()
plt.tight_layout()
plt.show()

# --- 2) CÁLCULO DEL PROMEDIO CON LAS SEÑALES ALINEADAS ---
print("\n--- Calculando promedio alineado ---")

N = len(segmentos_vectorizados)

# Encontrar el punto de anclaje
puntos = np.asarray(puntos_final_erp, dtype=int)
C = int(np.max(puntos))

# Calcular el largo total necesario después del corrimiento
min_puntos = int(np.min(puntos))
# La longitud del vector alineado será la máxima longitud + el máximo corrimiento
aligned_len = max_len + C - min_puntos

# Construir la matriz alineada con padding NaN
mat_alineada = np.full((N, aligned_len), np.nan, dtype=float)

for i, (vec, p_i) in enumerate(zip(segmentos_vectorizados, puntos)):
    # Calcular el punto de inicio para la colocación
    start = C - int(p_i)
    mat_alineada[i, start : start + len(vec)] = vec

# Promedio alineado (ignorando NaN) y estadísticos
promedio_alineado = np.nanmean(mat_alineada, axis=0)
desvio_alineado = np.nanstd(mat_alineada, axis=0, ddof=1)
n_validos = np.sum(~np.isnan(mat_alineada), axis=0)
sem_alineado = np.where(n_validos > 1, desvio_alineado / np.sqrt(n_validos), np.nan)

# importante!!! habría que agregar que se muestre el resultado del valor máximo para tener el valor del pico y comparar con otros casos

# Guardar resultados
path_prom_alineado = os.path.join(OUTDIR, 'promedio_segmentos_ALINEADOS.csv')
pd.DataFrame({'promedio_alineado': promedio_alineado}).to_csv(path_prom_alineado, index=False)
print(f"Promedio ALINEADO guardado en '{path_prom_alineado}'.")


# Plot del promedio alineado
plt.figure(figsize=(10, 5))
plt.plot(promedio_alineado, label='Promedio alineado')
plt.fill_between(np.arange(promedio_alineado.size),
                 promedio_alineado - sem_alineado,
                 promedio_alineado + sem_alineado,
                 alpha=0.2, label='±SEM')
plt.axvline(C, linestyle='--', alpha=0.6, label=f'Punto de alineación (col {C})')
plt.title('Promedio de segmentos ALINEADOS por punto_final_erp')
plt.xlabel('Muestras (eje alineado)')
plt.ylabel('Amplitud (uV)')
plt.legend()
plt.tight_layout()
plt.show()







# %%
