'''
OBJETIVO => prueba de alineación de ERPs en señales EEG a partir del algoritmo de Juliana 
sin uso de ventanas, con la distribución Normal para detección de dos puntos de alineación.
IMPORTANTE!!! => HAY QUE AGREGAR EL CÁLCULO DEL PICO MÁXIMO DE LOS PROMEDIOS PARA PODER HACER COMPARACIONES ENTRE RESULTADOS
'''
# %%
# LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from a_mis_funciones import encontrar_puntos_cambio_optimizada_por_refinamiento_gamma
from a_mis_funciones import estandarizar_segmento


# %%
# FUNCIONES

# --- Función para identificar los dos puntos de alineación en un segmento ---
def identificar_puntos_alineacion_erp(segmento_data):
    """
    Identifica los dos puntos de alineación del ERP en un segmento de datos.
    Parameters:
    segmento_data (pd.DataFrame o np.array): El segmento de EEG a analizar.
    Returns:
    tuple: Una tupla con los dos puntos de alineación (j, m).
    """
    
    # Estandarizar el segmento
    segmento_std=estandarizar_segmento(segmento_data)
    segmento = segmento_std + 1e-6
    
    # Graficar segmento estandarizado
    intervalo_muestras = 20
    plt.figure(figsize=(10, 6))
    plt.plot(segmento, label='Señal')
    plt.title("Señal Estandarizada")
    plt.xlabel("Muestras")
    plt.ylabel("Valor")
    for i in range(0, len(segmento), intervalo_muestras):
        plt.axvline(x=i, color='gray', linestyle=':', linewidth=0.7)
    plt.legend()
    plt.show()

    # Encontrar los dos puntos de transición usando la función optimizada
    paso_inicial = 10
    intervalo_muestras = 50
    puntos_transicion = encontrar_puntos_cambio_optimizada_por_refinamiento_gamma(segmento,paso_inicial,intervalo_muestras)
    
    print(f"Puntos de Transición = {puntos_transicion}")
    
    # Si la función devuelve una tupla, la retornamos
    if isinstance(puntos_transicion, tuple) and len(puntos_transicion) == 2:
        return puntos_transicion
    else:
        # Si no se encuentran los dos puntos, devolver (None, None)
        return (None, None)


def to_1d_array(x):
    """Devuelve un np.ndarray 1D a partir de Series/DataFrame/array/list."""
    if isinstance(x, pd.Series):
        return x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        return x.iloc[:, -1].to_numpy()
    else:
        return np.asarray(x).reshape(-1)


# %%
# --- CONFIGURACIÓN GLOBAL ---
#CARPETA_SEGMENTOS = 'Rdos_señal_sintetica_3' # Carpeta donde están los archivos CSV con el segmento de la señal sintética
CARPETA_SEGMENTOS = r'6_Rdos_Señal_PseudoReal_1\Filtradas\Size_1' # Carpeta donde están los archivos CSV con el segmento de la señal pseudosintética 
FRECUENCIA_MUESTREO = 250
LONGITUD_SEGMENTO_MUESTRAS = 500


# --- Paso 1: Cargar segmentos y calcular sus puntos de alineación ---
segmentos_erp = []
puntos_alineacion_jm = [] # Almacenará tuplas (j, m)
nombres_archivos_csv = sorted([f for f in os.listdir(CARPETA_SEGMENTOS) if f.endswith('.csv')])
print(nombres_archivos_csv)

if not nombres_archivos_csv:
    print(f"Error: No se encontraron archivos CSV en la carpeta '{CARPETA_SEGMENTOS}'.")
    exit()

print(f"Encontrados {len(nombres_archivos_csv)} archivos CSV en '{CARPETA_SEGMENTOS}'.")


for i, nombre_archivo in enumerate(nombres_archivos_csv):
    ruta_completa = os.path.join(CARPETA_SEGMENTOS, nombre_archivo)
    print(ruta_completa)
    try:
        segmento_actual = pd.read_csv(ruta_completa)
        segmento_actual = segmento_actual['amplitude']
        segmentos_erp.append(segmento_actual)
        
        puntos_alineacion = identificar_puntos_alineacion_erp(segmento_actual)
        puntos_alineacion_jm.append(puntos_alineacion)
        
        print(f"'{nombre_archivo}': Puntos de alineación detectados = {puntos_alineacion}")

    except Exception as e:
        print(f"Error al cargar o procesar '{nombre_archivo}': {e}")

num_segmentos = len(segmentos_erp)
if num_segmentos == 0:
    print("No se pudieron cargar segmentos válidos. Saliendo.")
    exit()



# Asegurar que los puntos de alineación sean tuplas válidas y dentro de los límites
puntos_final_erp = []
for p_tuple in puntos_alineacion_jm:
    if p_tuple is not None and len(p_tuple) == 2 and all(isinstance(x, int) for x in p_tuple):
        # Asegurar que j < m y que estén dentro del rango
        j, m = sorted(p_tuple)
        j = min(j, LONGITUD_SEGMENTO_MUESTRAS - 2)
        m = min(m, LONGITUD_SEGMENTO_MUESTRAS - 1)
        puntos_final_erp.append((j, m))
    else:
        # Usar un valor por defecto si no se encontraron puntos válidos
        puntos_final_erp.append((None, None))

print(f"\n--- Resumen ---")
print(f"Se procesaron {num_segmentos} segmentos.")
print(f"Pares de puntos de alineación calculados: {puntos_final_erp}")

# %%
# Guardar los pares de puntos de alineación en un CSV
df_puntos_alineacion = pd.DataFrame({
    'Nombre_Archivo': nombres_archivos_csv,
    'Punto_j': [p[0] for p in puntos_final_erp],
    'Punto_m': [p[1] for p in puntos_final_erp]
})
OUTDIR = r'11_Rdos_alineacion_DosPuntos\2_PseudoReal\1_ERP_1\2_Gamma'
os.makedirs(OUTDIR, exist_ok=True)


nombre_archivo_puntos=os.path.join(OUTDIR, "puntos_alineacion_erp.csv")

os.makedirs(os.path.dirname(nombre_archivo_puntos), exist_ok=True)
df_puntos_alineacion.to_csv(nombre_archivo_puntos, index=False)
print(f"Pares de puntos de alineación guardados en '{nombre_archivo_puntos}'.")

# %% Promedio de segmentos (sin alinear)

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


# %%
# --- CÁLCULO DEL PROMEDIO CON LAS SEÑALES ALINEADAS 
print("\n--- Calculando promedio alineado (dos puntos) ---")

N = len(segmentos_vectorizados)
# Convertir la lista de tuplas a un array de NumPy para facilitar las operaciones
puntos_jm = np.array(puntos_final_erp)

# Usar el primer punto de alineación (j) para el anclaje
puntos_j = puntos_jm[:, 0]
# El punto de anclaje común C es el máximo de todos los puntos j
C = int(np.nanmax(puntos_j))

# Calcular el largo total necesario para la matriz alineada
# Necesitamos considerar la posición del segundo punto de cambio (m)
puntos_m = puntos_jm[:, 1]
max_distancia_desde_j_a_fin = np.nanmax(len(segmento) - puntos_j)
aligned_len = C + int(max_distancia_desde_j_a_fin)

# Construir la matriz alineada con padding NaN
mat_alineada = np.full((N, aligned_len), np.nan, dtype=float)

# Alinear cada segmento
for i, (vec, p_tuple) in enumerate(zip(segmentos_vectorizados, puntos_final_erp)):
    p_j, p_m = p_tuple
    if p_j is not None and p_m is not None:
        start = C - p_j
        mat_alineada[i, start : start + len(vec)] = vec

# Promedio alineado (ignorando NaN) y estadísticos
promedio_alineado = np.nanmean(mat_alineada, axis=0)
desvio_alineado = np.nanstd(mat_alineada, axis=0, ddof=1)
n_validos = np.sum(~np.isnan(mat_alineada), axis=0)
sem_alineado = np.where(n_validos > 1, desvio_alineado / np.sqrt(n_validos), np.nan)

# Guardar resultados
path_prom_alineado = os.path.join(OUTDIR, 'promedio_segmentos_ALINEADOS_par.csv')
pd.DataFrame({'promedio_alineado': promedio_alineado}).to_csv(path_prom_alineado, index=False)
print(f"Promedio ALINEADO con 2 puntos guardado en '{path_prom_alineado}'.")

# Plot del promedio alineado
plt.figure(figsize=(10, 5))
plt.plot(promedio_alineado, label='Promedio alineado')
plt.fill_between(np.arange(promedio_alineado.size),
                 promedio_alineado - sem_alineado,
                 promedio_alineado + sem_alineado,
                 alpha=0.2, label='±SEM')

# Marcar el punto de anclaje j
plt.axvline(C, linestyle='--', color='blue', alpha=0.6, label=f'Punto de anclaje (j, col {C})')
plt.title('Promedio de segmentos ALINEADOS por punto j - Distribución Gamma')
plt.xlabel('Muestras (eje alineado)')
plt.ylabel('Amplitud (uV)')
plt.legend()
plt.tight_layout()
plt.show()
# %%
