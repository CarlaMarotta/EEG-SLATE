'''
OBJETIVO => partir de la base de datos con los segmentos obtenidos de los archivos .mat, calcular el 
segmento promedio por sujeto, trial y stim CON ALINEACIÓN a partir de la distribución de Laplace.

Este script parte del archivo BaseDeDatos_P300_Unificada_PZ generado por el script 9_2_Segmentacion_Real.py
y obtiene como salida el archivo promedios_alineados_unificados.csv

Prevé la estandarización de la información previo al cálculo de los puntos de transición y la posibilidad de filtrar los 
datos de entrada o no.

CAMBIAR LA CARPETA DE SALIDA PARA QUE NO SE PISEN LOS RESULTADOS SI SE CAMBIA ALGÚN PARÁMETRO

'''


#*********************************************************
# VERSIÓN CON FILTROS

# %%
# LIBRERÍAS
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os
from scipy.signal import butter, filtfilt, iirnotch  # ¡LIBRERÍAS NECESARIAS!

# Se asume que estas funciones están disponibles
from a_mis_funciones import encontrar_puntos_cambio_optimizada_por_refinamiento_laplace_fast
from a_mis_funciones import encontrar_puntos_cambio_optimizada_por_refinamiento_gamma
from a_mis_funciones import encontrar_puntos_cambio_optimizada_por_refinamiento
from a_mis_funciones import estandarizar_segmento


#%%
# --- CONFIGURACIÓN GLOBAL Y DE PRE-PROCESAMIENTO ---
RUTA =  Path('7_data_real_csv/2_SegmentosP300_250_Muestras_CZ')
ARCHIVO_DATOS = RUTA / 'PS08/segmentos_P300S08_per_sample_CZ_Mod.csv' 
CARPETA_RESULTADOS = Path('22_Rdos_Promedio_Real_Alineado_DosPuntos_Gamma_tmin_0_4/PS08') 

os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

CANAL_PROCESADO = 'CZ'

distrib='gamma' 

# --- Interruptores y parámetros de Pre-procesamiento ---
tmin=0.4
tmax=0.8

# --- Interruptores y parámetros de Pre-procesamiento ---
FS = 250  # Frecuencia de muestreo (Hz) 
INICIO_PUNTO_BUSQUEDA=int(FS*tmin+1)
FIN_PUNTO_BUSQUEDA=int(FS*tmax+1)

APLICAR_FILTRO_NOTCH = True
APLICAR_FILTRO_PASABANDA = True 
RECHAZAR_ARTEFACTOS = False

# Parámetros del filtro Notch
NOTCH_FREQ = 50.0
QUALITY_FACTOR = 30.0

# Parámetros del filtro Pasa-Banda
LOWCUT = 0.5
HIGHCUT = 30.0
ORDER = 4

# Parámetro del rechazo de artefactos
UMBRAL_AMPLITUD = 80.0

# FUNCIONES 
def identificar_puntos_alineacion_erp(segmento_data, distribucion):
    # Estandariza el segmento antes de buscar los puntos de cambio
    segmento = estandarizar_segmento(segmento_data)
    subsegmento=segmento[INICIO_PUNTO_BUSQUEDA:FIN_PUNTO_BUSQUEDA]
  
    paso_inicial = 25
    intervalo_muestras=25
    
    dist = distribucion.lower()
    
    if dist == 'gamma':
        # La distribución Gamma requiere valores estrictamente positivos
        subsegmento = subsegmento + 1e-6
        puntos_transicion = encontrar_puntos_cambio_optimizada_por_refinamiento_gamma(
            subsegmento, paso_inicial, intervalo_muestras
        )
        
    elif dist == 'laplace':
        puntos_transicion = encontrar_puntos_cambio_optimizada_por_refinamiento_laplace_fast(
            subsegmento, paso_inicial, intervalo_muestras
        )
        
    elif dist == 'normal':
        puntos_transicion = encontrar_puntos_cambio_optimizada_por_refinamiento(
            subsegmento, paso_inicial, intervalo_muestras
        )
        
    else:
        raise ValueError("Distribución no reconocida. Usa: 'normal', 'laplace' o 'gamma'.")

    # Si la función devuelve una tupla con los dos puntos, la retornamos
    if isinstance(puntos_transicion, tuple) and len(puntos_transicion) == 2:
        return puntos_transicion
    else:
        return (None, None)

def to_1d_array(x):
    if isinstance(x, pd.Series):
        return x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        return x.iloc[:, -1].to_numpy() # Asume que la última columna es la de interés si es un DF
    else:
        return np.asarray(x).reshape(-1)


# PASO 0: Cargar los datos

print(f"Cargando datos desde '{ARCHIVO_DATOS}'...")
df_total = pd.read_csv(ARCHIVO_DATOS, sep=',')
print(f"Datos cargados. Se encontraron {len(df_total)} segmentos iniciales.")

#columnas_eeg = [col for col in df_total.columns if col.startswith('OZ_muestra_')]
columnas_eeg = [col for col in df_total.columns if col.startswith(f'{CANAL_PROCESADO}_muestra_')]
LONGITUD_SEGMENTO_MUESTRAS = len(columnas_eeg)

# PASO 1: Pre-procesamiento opcional (Filtros y Rechazo de Artefactos)

# --- Filtro Notch (se aplica primero) ---
if APLICAR_FILTRO_NOTCH:
    print("\n--- Aplicando Filtro Notch ---")
    b_notch, a_notch = iirnotch(NOTCH_FREQ, QUALITY_FACTOR, FS)
    eeg_notch_filtrado = df_total[columnas_eeg].apply(
        lambda row: filtfilt(b_notch, a_notch, row),
        axis=1, result_type='expand'
    )
    eeg_notch_filtrado.columns = columnas_eeg
    df_total[columnas_eeg] = eeg_notch_filtrado
    print(f"Filtro Notch aplicado a {NOTCH_FREQ} Hz.")

# --- Filtro Pasa-Banda ---
if APLICAR_FILTRO_PASABANDA:
    print("\n--- Aplicando Filtro Pasa-Banda ---")
    def butter_bandpass(lowcut, highcut, FS, order=5):
        nyq = 0.5 * FS
        low, high = lowcut / nyq, highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a
    
    b_bp, a_bp = butter_bandpass(LOWCUT, HIGHCUT, FS, order=ORDER)
    eeg_filtrado = df_total[columnas_eeg].apply(
        lambda row: filtfilt(b_bp, a_bp, row),
        axis=1, result_type='expand'
    )
    eeg_filtrado.columns = columnas_eeg
    df_total[columnas_eeg] = eeg_filtrado
    print(f"Filtro Pasa-Banda aplicado ({LOWCUT}-{HIGHCUT} Hz).")

# --- Rechazo de Artefactos por Amplitud ---
if RECHAZAR_ARTEFACTOS:
    print("\n--- Aplicando Rechazo de Artefactos por Amplitud ---")
    segmentos_antes = len(df_total)
    max_vals = df_total[columnas_eeg].max(axis=1)
    min_vals = df_total[columnas_eeg].min(axis=1)
    condicion_mantener = (max_vals < UMBRAL_AMPLITUD) & (min_vals > -UMBRAL_AMPLITUD)
    df_total = df_total[condicion_mantener]
    segmentos_despues = len(df_total)
    print(f"Umbral de rechazo: +/- {UMBRAL_AMPLITUD} µV.")
    print(f"Segmentos descartados: {segmentos_antes - segmentos_despues}")
    print(f"Segmentos restantes: {segmentos_despues}")

# PASO 2: Agrupar los datos pre-procesados

grupos = df_total.groupby(['sujeto', 'trial', 'stim'])
print(f"\nSe encontraron {len(grupos)} grupos para procesar con los datos pre-procesados.")

# Lista para almacenar los promedios de cada grupo
resultados_promedios = []

# LISTA AÑADIDA: para almacenar los puntos j y m de CADA segmento
resultados_puntos_jm = [] 


# PASO 3: Iterar, alinear y promediar (incluye el cálculo y almacenamiento de j y m individuales)
LONGITUD_FINAL = FS 

for (sujeto, trial, stim), grupo_df in grupos:
    print(f"\n--- Procesando Grupo: Sujeto={sujeto}, Trial={trial}, Stim={stim} ---")
    flash_value = grupo_df['flash'].iloc[0]
    segmentos_erp = [fila.to_numpy() for _, fila in grupo_df[columnas_eeg].iterrows()]
    
    # Obtener los índices originales del DataFrame para poder vincular los resultados
    indices_originales = grupo_df.index.tolist() 

    # Calcula los puntos de alineación (j, m) para cada segmento
    puntos_alineacion_jm = [identificar_puntos_alineacion_erp(s,distrib) for s in segmentos_erp]
    
    puntos_final_erp = []
    valid_indices_en_grupo = []
    
    # Recorrido para almacenar los puntos de CADA segmento y vincularlos
    for i, p_tuple in enumerate(puntos_alineacion_jm):
        j_val, m_val = None, None
        es_valido = False
        
        if p_tuple and all(isinstance(x, (int, np.integer)) for x in p_tuple):
            # Asegura que j sea el punto anterior y m el posterior
            j_val, m_val = sorted(p_tuple) 
            j_val += INICIO_PUNTO_BUSQUEDA      
            m_val += INICIO_PUNTO_BUSQUEDA 
            es_valido = True
            puntos_final_erp.append((j_val, m_val))
            valid_indices_en_grupo.append(i)
        else:
            puntos_final_erp.append((None, None))
            
        # Almacenar el resultado de CADA segmento en la lista 'resultados_puntos_jm'
        resultados_puntos_jm.append({
            'sujeto': sujeto, 
            'trial': trial, 
            'stim': stim, 
            'flash': flash_value,
            'indice_df_original': indices_originales[i], # Columna útil para referencia
            'j_punto': j_val, 
            'm_punto': m_val,
            'valido': es_valido
        })
    
    # CONTINUACIÓN DEL PROCESO DE ALINEACIÓN POR GRUPO
    puntos_jm = np.array(puntos_final_erp, dtype=object) # Usar dtype=object por los None
    segmentos_validos = [to_1d_array(segmentos_erp[i]) for i in valid_indices_en_grupo]
    puntos_j_validos = np.array([p[0] for p in puntos_jm if p[0] is not None], dtype=int)
    
    
    if not segmentos_validos:
        print("  ADVERTENCIA: No se encontraron puntos de alineación válidos. Saltando.")
        continue

        
    # C es el anclaje, definido como el máximo de todos los j válidos
    C = int(np.max(puntos_j_validos)) 
    mediana_pj = np.median(puntos_j_validos)
    MUESTRAS_ANTES_DE_C = int(C - mediana_pj)
    MUESTRAS_ANTES_DE_C = max(10, MUESTRAS_ANTES_DE_C)
    
    max_distancia_desde_j_a_fin = max(len(s) - p_j for s, p_j in zip(segmentos_validos, puntos_j_validos))
    aligned_len = C + int(max_distancia_desde_j_a_fin)
    
    mat_alineada = np.full((len(segmentos_validos), aligned_len), np.nan)
    
    for i, (vec, p_j) in enumerate(zip(segmentos_validos, puntos_j_validos)):
        vec = to_1d_array(vec)
        L = len(vec)
        start = C - p_j
        end = start + len(vec)
        if start >= 0 and end <= aligned_len:
            mat_alineada[i, start:end] = vec

    promedio_alineado = np.nanmean(mat_alineada, axis=0)
    L_aligned = len(promedio_alineado)
    
    START_FINAL = max(0, C - MUESTRAS_ANTES_DE_C)         
    END_FINAL   = START_FINAL + LONGITUD_FINAL
    
    if END_FINAL > L_aligned:                             
        END_FINAL = L_aligned
        START_FINAL = max(0, END_FINAL - LONGITUD_FINAL)

    promedio_final = promedio_alineado[START_FINAL:END_FINAL]
    assert len(promedio_final) == LONGITUD_FINAL
    
    # Almacenar el promedio y el anclaje C (max j)
    resultado_actual = {
        'sujeto': sujeto, 'trial': trial, 'stim': stim, 'flash': flash_value,
        'promedio_alineado': promedio_final, 'n_validos': len(segmentos_validos), 'anclaje_C': C
    }
    resultados_promedios.append(resultado_actual)

print("\n✅ Procesamiento de todos los grupos finalizado.")
print("\n=== Verificando longitudes de segmentos promedio ===")
longitudes = [len(r['promedio_alineado']) for r in resultados_promedios]
print("Longitudes únicas:", set(longitudes))

# PASO 4: Crear los gráficos en formato GRID por cada TRIAL

print("\nGenerando gráficos en formato GRID...")



if resultados_promedios:
  df_resultados = pd.DataFrame(resultados_promedios)
    
  # Una figura por (sujeto, trial)
  for (sujeto, trial), trial_group_df in df_resultados.groupby(['sujeto', 'trial']):
    
    # 1) Stims únicos y ordenados
    stims_unicos = sorted(trial_group_df['stim'].unique())
    n = len(stims_unicos)

    # 2) Layout: hasta 4 columnas por fila
    cols = min(4, n if n > 0 else 1)
    rows = math.ceil(n / cols) if n > 0 else 1

    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), sharex=True, sharey=True)
    fig.suptitle(f'Promedios Alineados por Estímulo - Sujeto {sujeto}, Trial {trial}', fontsize=20)

    axes = np.atleast_1d(axes).flatten()

    # 3) Plot por estímulo
    for i, stim in enumerate(stims_unicos):
        row = trial_group_df.loc[trial_group_df['stim'] == stim].iloc[0]

        flash_value = int(row['flash'])
        promedio = row['promedio_alineado']
        anclaje = int(row['anclaje_C'])

        ax = axes[i]
        color = 'orangered' if flash_value == 2 else 'dodgerblue'
        label = 'Target' if flash_value == 2 else 'No-Target'

        ax.plot(promedio, color=color, label=label)
        ax.axvline(anclaje, color='gray', linestyle='--', alpha=0.7, label=f'Anclaje ({anclaje})')
        ax.set_title(f'Stim {int(stim)} (Flash={flash_value})')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()

        # --- Líneas y límites de amplitud ---
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axhline(30, color='gray', linestyle='--', linewidth=0.8)
        ax.axhline(-30, color='gray', linestyle='--', linewidth=0.8)
        ax.set_ylim(-30, 30)

        # --- Etiquetas de ejes solo en bordes ---
        if i // cols == rows - 1:
            ax.set_xlabel("Tiempo (muestras)")
        if i % cols == 0:
            ax.set_ylabel("Amplitud [µV]")

    # 4) Apagar ejes sobrantes
    for j in range(n, len(axes)):
        axes[j].axis('off')
        
    # 5) Guardar gráfico
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    nombre_grafico = f"Grid_Sujeto_{sujeto}_Trial_{trial}.png"
    ruta_grafico = os.path.join(CARPETA_RESULTADOS, nombre_grafico)
    plt.savefig(ruta_grafico)
    plt.close(fig)

print(f"Gráficos guardados en la carpeta '{CARPETA_RESULTADOS}'.")

# NUEVO PASO 5: Guardar TODOS los promedios en un ÚNICO archivo CSV

print("\nPreparando el archivo CSV unificado con todos los promedios...")

if 'CANAL_PROCESADO' not in locals():
    CANAL_PROCESADO = 'CZ' 
if 'LONGITUD_FINAL_DESEADA' not in locals():
    LONGITUD_FINAL_DESEADA = 250

if resultados_promedios:
    df_final_resultados = pd.DataFrame(resultados_promedios)
    
    # 1. Función para reajustar los arrays a la longitud final
    def resize_array_to_final(arr, target_length):
        if len(arr) > target_length:
            # Truncamiento
            return arr[:target_length] 
        elif len(arr) < target_length:
            # Relleno con NaN
            padding = np.full(target_length - len(arr), np.nan)
            return np.concatenate([arr, padding])
        else:
            return arr

    # 2. Aplicar el reajuste y truncamiento/padding
    resized_promedios = df_final_resultados['promedio_alineado'].apply(
        lambda x: resize_array_to_final(x, LONGITUD_FINAL_DESEADA)
    )
    
    # 3. Convertir la lista de arrays en un DataFrame de muestras
    df_muestras = pd.DataFrame(resized_promedios.tolist(), index=df_final_resultados.index)
    
    # 4. ASIGNAR NOMBRES DE COLUMNA CORREGIDOS
    # Usamos CANAL_PROCESADO para obtener el formato 'CZ_muestra_i'
    df_muestras.columns = [f'{CANAL_PROCESADO}_muestra_{i}' for i in range(LONGITUD_FINAL_DESEADA)]
    
    # 5. Unir el DataFrame de información (ID columns) con el de muestras (Feature columns)
    df_info = df_final_resultados[['sujeto', 'trial', 'stim', 'flash', 'n_validos', 'anclaje_C']]
    df_exportar = pd.concat([df_info, df_muestras], axis=1)

    # 6. Guardar el DataFrame final en un archivo CSV
    ruta_csv_final = os.path.join(CARPETA_RESULTADOS, 'ERP_Promediado_Wide_CZ.csv')
    df_exportar.to_csv(ruta_csv_final, sep=',', index=False, decimal='.') 
    
    print(f"Archivo CSV unificado guardado exitosamente en '{ruta_csv_final}'.")
    print("\n--- Vista previa de los promedios guardados ---")
    print(df_exportar.head())


# NUEVO PASO 6: Guardar los puntos J y M individuales de cada segmento 💾

print("\nPreparando el archivo CSV unificado con los puntos J y M por segmento...")

if resultados_puntos_jm:
    df_puntos_jm = pd.DataFrame(resultados_puntos_jm)
    
    # Reordenar columnas para una mejor lectura
    columnas_ordenadas = ['sujeto', 'trial', 'stim', 'flash', 'indice_df_original', 'valido', 'j_punto', 'm_punto']
    df_puntos_jm = df_puntos_jm[columnas_ordenadas]

    # Guardar el DataFrame final en un archivo CSV
    ruta_csv_puntos = os.path.join(CARPETA_RESULTADOS, 'puntos_transicion_j_m_individuales.csv')
    df_puntos_jm.to_csv(ruta_csv_puntos, sep=';', index=False, decimal='.')
    
    print(f"Archivo CSV con puntos J y M individuales guardado exitosamente en '{ruta_csv_puntos}'.")
    print("\n--- Vista previa de los puntos J y M guardados ---")
    print(df_puntos_jm.head())
# %%
