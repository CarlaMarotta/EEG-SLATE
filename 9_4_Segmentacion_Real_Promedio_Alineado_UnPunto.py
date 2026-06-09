'''
OBJETIVO => partir de la base de datos con los segmentos obtenidos de los archivos .mat, calcular el 
segmento promedio por sujeto, trial y stim CON ALINEACIÓN a partir de la distribución de Laplace.

Este script parte del archivo BaseDeDatos_P300_Unificada_PZ generado por el script 9_2_Segmentacion_Real_250.py
y obtiene como salida el archivo promedios_alineados_unificados.csv

Prevé la estandarización de la información previo al cálculo de los puntos de transición y la posibilidad de filtrar los 
datos de entrada o no.

CAMBIAR LA CARPETA DE SALIDA PARA QUE NO SE PISEN LOS RESULTADOS SI SE CAMBIA ALGÚN PARÁMETRO

'''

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
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_fast
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_gamma_fast
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_laplace_fast
from a_mis_funciones import estandarizar_segmento


#%%
# --- CONFIGURACIÓN GLOBAL Y DE PRE-PROCESAMIENTO ---
RUTA =  Path('7_data_real_csv/2_SegmentosP300_250_Muestras_CZ')
ARCHIVO_DATOS = RUTA / 'PS02/segmentos_P300S02_per_sample_CZ_Mod.csv' 
CARPETA_RESULTADOS = Path('17_Rdos_Promedio_Real_Alineado_UnPunto_Gamma/PS02') 
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
distrib='gamma' # gamma

CANAL_PROCESADO = 'CZ'

tmin=0.0
tmax=0.8  #este parámetros estaba seteado en DrugSignal.py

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

# %%
# FUNCIONES 
def identificar_puntos_alineacion_erp(segmento_data, distribucion):
    # Estandariza el segmento antes de buscar los puntos de cambio
    segmento = estandarizar_segmento(segmento_data)
    subsegmento=segmento[INICIO_PUNTO_BUSQUEDA:FIN_PUNTO_BUSQUEDA]
       
    dist = distribucion.lower()
    
    if dist == 'gamma':
        # La distribución Gamma requiere valores estrictamente positivos
        subsegmento = subsegmento + 1e-6
        punto_transicion = encontrar_punto_cambio_verosimilitud_gamma_fast(subsegmento, min_size=10,eps=1e-12,max_iter=30,tol=1e-8,graficar=False)
        
    elif dist == 'laplace':
        punto_transicion = encontrar_punto_cambio_verosimilitud_laplace_fast(subsegmento, min_size=10, eps_scale=1e-12, graficar=False)
        
    elif dist == 'normal':
        punto_transicion = encontrar_punto_cambio_verosimilitud_normal_fast(subsegmento, min_size=10, eps_var=1e-12, graficar=False)
        
    else:
        raise ValueError("Distribución no reconocida. Usa: 'normal', 'laplace' o 'gamma'.")
    
    return punto_transicion
       
   

def to_1d_array(x):
    if isinstance(x, pd.Series):
        return x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        return x.iloc[:, -1].to_numpy() # Asume que la última columna es la de interés si es un DF
    else:
        return np.asarray(x).reshape(-1)


# %%
# PASO 0: Cargar los datos

print(f"Cargando datos desde '{ARCHIVO_DATOS}'...")
df_total = pd.read_csv(ARCHIVO_DATOS, sep=',')
print(f"Datos cargados. Se encontraron {len(df_total)} segmentos iniciales.")

columnas_eeg = [col for col in df_total.columns if col.startswith(f'{CANAL_PROCESADO}_muestra_')]
LONGITUD_SEGMENTO_MUESTRAS = len(columnas_eeg)


# PASO 1: Pre-procesamiento opcional (Filtros y Rechazo de Artefactos)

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

if APLICAR_FILTRO_PASABANDA:
    print("\n--- Aplicando Filtro Pasa-Banda ---")
    def butter_bandpass(lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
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
resultado_punto = [] 


# PASO 3: Iterar, alinear y promediar (incluye el cálculo y almacenamiento de j individuales)
LONGITUD_FINAL = FS          # 250
   
for (sujeto, trial, stim), grupo_df in grupos:
    print(f"\n--- Procesando Grupo: Sujeto={sujeto}, Trial={trial}, Stim={stim} ---")
    flash_value = grupo_df['flash'].iloc[0]
    segmentos_erp = [fila.to_numpy() for _, fila in grupo_df[columnas_eeg].iterrows()]
    indices_originales = grupo_df.index.tolist()

    # 1) Punto de alineación j para cada segmento
    punto_alineacion_resultados = [identificar_puntos_alineacion_erp(s,distrib) for s in segmentos_erp]

    puntos_j_validos_para_alineacion = []
    valid_indices_en_grupo = []

    for i, j_resultado in enumerate(punto_alineacion_resultados):
        j_val = None
        es_valido = False

        if isinstance(j_resultado, (int, np.integer)) or (j_resultado is not None and str(j_resultado).isdigit()):
            j_val = int(j_resultado)+INICIO_PUNTO_BUSQUEDA
            es_valido = True
            puntos_j_validos_para_alineacion.append(j_val)
            valid_indices_en_grupo.append(i)

        resultado_punto.append({
            'sujeto': sujeto,
            'trial': trial,
            'stim': stim,
            'flash': flash_value,
            'indice_df_original': indices_originales[i],
            'j_punto': j_val,
            'valido': es_valido
        })

    if not puntos_j_validos_para_alineacion:
        print("  ADVERTENCIA: No se encontraron puntos de alineación válidos (j). Saltando grupo.")
        continue

    # 2) Segmentos y j válidos
    segmentos_validos = [to_1d_array(segmentos_erp[i]) for i in valid_indices_en_grupo]
    puntos_j_validos = np.array(puntos_j_validos_para_alineacion, dtype=int)

    # 3) Anclaje de grupo (C = j más tardío)
    C = int(np.max(puntos_j_validos))  # anclaje común en la matriz grande
   
    MUESTRAS_ANTES_DE_C = int(np.median(puntos_j_validos))
    MUESTRAS_ANTES_DE_C = max(10, MUESTRAS_ANTES_DE_C)  # opcional, mantener mínimo 10 como antes

    # 4) Determinar longitud necesaria de la matriz alineada
    max_distancia_desde_j_a_fin = max(len(s) - p_j for s, p_j in zip(segmentos_validos, puntos_j_validos))
    aligned_len = C + int(max_distancia_desde_j_a_fin)

    mat_alineada = np.full((len(segmentos_validos), aligned_len), np.nan)

    # 5) Alinear cada segmento en la matriz grande
    for i, (vec, p_j) in enumerate(zip(segmentos_validos, puntos_j_validos)):
        vec = to_1d_array(vec)
        L = len(vec)

        start = C - p_j
        end   = start + L

        if start >= 0 and end <= aligned_len:
            mat_alineada[i, start:end] = vec
        else:
            # En un mundo ideal esto no ocurre si aligned_len se calculó bien
            print(f"  Advertencia: segmento fuera de rango en grupo {sujeto}, trial {trial}, stim {stim}")

    # 6) Promedio alineado “grande”
    promedio_alineado = np.nanmean(mat_alineada, axis=0)
    L_aligned = len(promedio_alineado)

   
    # 7) Ventana final centrada en el punto fisiológico medio (como en Código 2)
    # Queremos que C quede aproximadamente en la posición MUESTRAS_ANTES_DE_C dentro de la ventana.

    START_FINAL = max(0, C - MUESTRAS_ANTES_DE_C)
    END_FINAL   = START_FINAL + LONGITUD_FINAL

    # Ajuste para no salir de rango si falta señal al final
    if END_FINAL > L_aligned:
        END_FINAL = L_aligned
        START_FINAL = max(0, END_FINAL - LONGITUD_FINAL)
    
    promedio_final = promedio_alineado[START_FINAL:END_FINAL]
    assert len(promedio_final) == LONGITUD_FINAL
    
      # Almacenar resultado del grupo
    resultado_actual = {
        'sujeto': sujeto,
        'trial': trial,
        'stim': stim,
        'flash': flash_value,
        'promedio_alineado': promedio_final,
        'n_validos': len(segmentos_validos),
        'anclaje_C': C,
        'start_ventana': START_FINAL,
        'end_ventana': END_FINAL
    }
    resultados_promedios.append(resultado_actual)

print("\n✅ Procesamiento de todos los grupos finalizado.")

print("\n=== Verificando longitudes de segmentos promedio ===")
longitudes = [len(r['promedio_alineado']) for r in resultados_promedios]
print("Longitudes únicas:", set(longitudes))



print("\n=== Verificando longitudes de segmentos promedio ===")

for r in resultados_promedios:
    largo = len(r['promedio_alineado'])
    if largo != 250:
        print(f"❌ ERROR: {r['sujeto']} Trial {r['trial']} Stim {r['stim']} → {largo} muestras")
    else:
        print(f"✔ OK: {r['sujeto']} Trial {r['trial']} Stim {r['stim']} → 250 muestras")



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
        ax.set_xlim(0, LONGITUD_FINAL)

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
    nombre_grafico = f"Grid_Sujeto_{sujeto}_Trial_UnPunto_{trial}.png"
    ruta_grafico = os.path.join(CARPETA_RESULTADOS, nombre_grafico)
    plt.savefig(ruta_grafico)
    plt.close(fig)

print(f"Gráficos guardados en la carpeta '{CARPETA_RESULTADOS}'.")



# PASO 5: Guardar TODOS los promedios en un ÚNICO archivo CSV

print("\nPreparando el archivo CSV unificado con todos los promedios...")

# Asumimos que las variables CANAL_PROCESADO ('CZ') y LONGITUD_FINAL_DESEADA (250) 
# están definidas en una sección anterior del script.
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



# PASO 6: Guardar el punto J individuales de cada segmento 💾

print("\nPreparando el archivo CSV unificado con los puntos J y M por segmento...")

if resultado_punto:
    df_puntos_jm = pd.DataFrame(resultado_punto)
    
    # Reordenar columnas para una mejor lectura
    columnas_ordenadas = ['sujeto', 'trial', 'stim', 'flash', 'indice_df_original', 'valido', 'j_punto']
    df_puntos_jm = df_puntos_jm[columnas_ordenadas]

    # Guardar el DataFrame final en un archivo CSV
    ruta_csv_puntos = os.path.join(CARPETA_RESULTADOS, 'punto_transicion_j_individuales.csv')
    df_puntos_jm.to_csv(ruta_csv_puntos, sep=',', index=False, decimal='.')
    
    print(f"Archivo CSV con puntos J y M individuales guardado exitosamente en '{ruta_csv_puntos}'.")
    print("\n--- Vista previa de los puntos J y M guardados ---")
    print(df_puntos_jm.head())
# %%


