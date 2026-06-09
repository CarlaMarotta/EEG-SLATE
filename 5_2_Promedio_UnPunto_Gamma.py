'''
OBJETIVO => prueba de alineación de ERPs artificiales en señales EEG a partir del algoritmo de Juliana 
sin uso de ventanas, con la distribución Gamma.

IMPORTANTE!!! => HAY QUE AGREGAR EL CÁLCULO DEL PICO MÁXIMO DE LOS PROMEDIOS PARA PODER HACER COMPARACIONES ENTRE RESULTADOS
'''

#%%
#LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

#from a_mis_funciones import encontrar_punto_cambio_verosimilitud_gamma_v2
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_gamma_fast
from a_mis_funciones import transformar_datos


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
    
        
    
    
    segmento = transformar_datos(segmento_data)
    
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
    #punto_transicion = encontrar_punto_cambio_verosimilitud_gamma_v2(segmento)
    punto_transicion = encontrar_punto_cambio_verosimilitud_gamma_fast(
    segmento,
    min_size=10,
    eps=1e-12,
    max_iter=30,
    tol=1e-8,
    graficar=True
)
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

# Guardar los puntos de alineación en un CSV
df_puntos_alineacion = pd.DataFrame({
    'Nombre_Archivo': nombres_archivos_csv,
    'Punto_Alineacion_Muestra': puntos_final_erp
})

OUTDIR = r'10_Rdos_alineacion_UnPunto\2_PseudoReal\1_ERP_1\2_Gamma'
os.makedirs(OUTDIR, exist_ok=True)

nombre_archivo_puntos = r'10_Rdos_alineacion_UnPunto\2_PseudoReal\1_ERP_1\2_Gamma/puntos_alineacion_erp.csv'
df_puntos_alineacion.to_csv(nombre_archivo_puntos, index=False)
print(f"Puntos de alineación guardados en '{nombre_archivo_puntos}'.")


#%% Promedio de segmentos (sin alinear)
# 1) Convertir a vectores 1D
segmentos_vectorizados = [to_1d_array(s) for s in segmentos_erp]

# 2) Validar longitudes
longitudes = {len(v) for v in segmentos_vectorizados}
if len(longitudes) != 1:
    detalles = [f"seg {i}: len={len(v)}" for i, v in enumerate(segmentos_vectorizados)]
    raise ValueError(
        "Los segmentos no tienen la misma cantidad de muestras.\n"
        f"Longitudes detectadas: {sorted(longitudes)}\n" + "\n".join(detalles)
    )

# 3) Matriz [n_segmentos, n_muestras]
mat = np.vstack(segmentos_vectorizados)  # shape: (N, L)

# 4) Promedio (y estadísticos)
promedio = np.nanmean(mat, axis=0)                 # shape: (L,)
desvio = np.nanstd(mat, axis=0, ddof=1)            # std muestral
sem = desvio / np.sqrt(mat.shape[0])               # error estándar de la media

# 5) Guardar promedio
path_prom = os.path.join(OUTDIR, 'promedio_segmentos_sin_alinear.csv')
pd.DataFrame({'promedio': promedio}).to_csv(path_prom, index=False)
print(f"Promedio sin alinear guardado en '{path_prom}'.")

# 6) Plot del promedio con banda ±SEM
plt.figure(figsize=(10, 5))
plt.plot(promedio, label='Promedio')
plt.fill_between(np.arange(promedio.size), promedio - sem, promedio + sem, alpha=0.2, label='±SEM')
plt.title('Promedio de segmentos (sin alinear)')
plt.xlabel('Muestras')
plt.ylabel('Amplitud (uV)')
plt.legend()
plt.tight_layout()
plt.show()


#%%
#Calcula el promedio con las señales alineadas
N = len(segmentos_vectorizados)
L = next(iter(longitudes))  # longitud de cada segmento
# Asegurar que los puntos estén en [0, L-1] e íntegros
puntos = np.asarray(puntos_final_erp, dtype=int)
puntos = np.clip(puntos, 0, L - 1)

# 3) Definir la columna de anclaje común: C = max(p_i)
C = int(np.max(puntos))

# 4) Calcular el largo total necesario después del corrimiento
#    aligned_len = L + C - min(p_i)
aligned_len = int(L + C - int(np.min(puntos)))

# 5) Construir la matriz alineada con padding NaN
mat_alineada = np.full((N, aligned_len), np.nan, dtype=float)

for i, (vec, p_i) in enumerate(zip(segmentos_vectorizados, puntos)):
    start = C - int(p_i)                # dónde empezar a colocar este segmento
    end = start + L
    mat_alineada[i, start:end] = vec    # colocar el segmento

# 6) Verificación (opcional): la columna C debería ser el punto de ERP para todos
# print("Chequeo columna anclaje C =", C)

# 7) Promedio alineado (ignorando NaN) y algunos estadísticos útiles
promedio_alineado = np.nanmean(mat_alineada, axis=0)
desvio_alineado = np.nanstd(mat_alineada, axis=0, ddof=1)
# SEM solo donde haya >=2 muestras válidas
n_validos = np.sum(~np.isnan(mat_alineada), axis=0)
sem_alineado = np.where(n_validos > 1, desvio_alineado / np.sqrt(n_validos), np.nan)

# 8) Guardar resultados
path_prom_alineado = os.path.join(OUTDIR, 'promedio_segmentos_ALINEADOS.csv')
pd.DataFrame({'promedio_alineado': promedio_alineado}).to_csv(path_prom_alineado, index=False)
print(f"Promedio ALINEADO guardado en '{path_prom_alineado}'.")

# (Opcional) guardar la matriz alineada por si querés inspeccionarla
path_mat_alineada = os.path.join(OUTDIR, 'matriz_segmentos_ALINEADOS.csv')
pd.DataFrame(mat_alineada).to_csv(path_mat_alineada, index=False)
print(f"Matriz de segmentos ALINEADOS (con NaN) guardada en '{path_mat_alineada}'.")

# 9) Plot del promedio alineado con banda ±SEM y la columna de anclaje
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
