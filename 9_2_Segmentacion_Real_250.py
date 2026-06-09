'''
OJO!!! IMPORTANTE!!! ESTE ES EL SCRIPT QUE SIRVE PARA ARMAR LA BASE DE DATOS POR CANAL
PARA LUEGO CALCULAR PROMEDIOS ALINEADOS Y SIN ALINEAR


Segmentación de la base original de datos reales.
OBJETIVO: obtener una base de datos con los segmentos de un determinado individuo POR CANAL.
Genera 1 segmento por cada stim (fila/columna) de cada trial (letra) para cada uno de 
los 10 experimentos (en cada fila)
Tenemos 7 palabras de 5 letras por individuo. Cada letra tiene 12 estímulos que se repiten 
10 veces.

Arma un archivo por cada sujeto y luego un archivo con todos los sujetos
Hay que seleccionar un canal => canal_seleccionado = ''

El archivo obtenido tendrá tantas filas como estímulos individuales se identifiquen en la base

'''
#%%
import pandas as pd
import os
from pathlib import Path
import numpy as np

#%%
# --- FUNCIÓN DE GUARDADO
def guardar_segmentos_csv(df_final, sujeto, canal_eeg, carpeta_destino, separador=','):
    """
    Guarda el DataFrame final de segmentos procesados en un archivo CSV.
    """
    if not os.path.exists(carpeta_destino):
        os.makedirs(carpeta_destino)
        
    output_filepath = os.path.join(carpeta_destino, f"segmentos_{sujeto}_{canal_eeg}.csv")
    
    try:
        df_final.to_csv(output_filepath, index=False, sep=separador)
        print(f"✅ Resultados guardados exitosamente en: {output_filepath}")
        return True
    except Exception as e:
        print(f"❌ Error al guardar el archivo: {e}")
        return False
# -----------------------------------


# 💡 DEFINIMOS EL NUEVO TAMAÑO DEL SEGMENTO
TAMANO_SEGMENTO = 250 

def procesar_sujeto_p300(input_filepath, canal_eeg):
    """
    Procesa un archivo CSV de un experimento P300 Speller para segmentar los datos por estímulo,
    creando segmentos de 250 muestras que se solapan.
    """
    print(f"--- Iniciando procesamiento para el archivo: {os.path.basename(input_filepath)} ---")
    print(f"Canal de EEG seleccionado: {canal_eeg}. Tamaño de segmento: {TAMANO_SEGMENTO} muestras.")

    # Paso 1: Cargar los datos y limpieza inicial
    try:
        df = pd.read_csv(input_filepath, sep=',') 
        df.columns = df.columns.str.strip() # Limpieza recomendada
        df[canal_eeg] = pd.to_numeric(df[canal_eeg], errors='coerce') 
        print(f"Archivo cargado correctamente. Total de muestras: {len(df)}")
    except FileNotFoundError:
        print(f"Error: El archivo no fue encontrado en la ruta: {input_filepath}")
        return None
    
    if canal_eeg not in df.columns:
        print(f"Error: El canal '{canal_eeg}' no se encuentra en las columnas del archivo.")
        print(f"Columnas disponibles: {list(df.columns)}")
        return None

    # Limpieza crítica y relleno de marcadores
    columnas_criticas = ['trial', canal_eeg]
    df = df.dropna(subset=columnas_criticas).reset_index(drop=True) 
    print(f"Muestras después de descartar registros críticos: {len(df)}")

    df['stim'] = df['stim'].ffill().fillna(0).astype(int)
    df['flash'] = df['flash'].ffill().fillna(0).astype(int)
    df['trial'] = df['trial'].astype(int)

    # Identificar el inicio de cada segmento (cambio en 'stim')
    # Usamos el índice de la muestra donde ocurre el cambio
    df['inicio_segmento'] = df['stim'].diff().ne(0)
    df.loc[0, 'inicio_segmento'] = True
    indices_inicio = df[df['inicio_segmento']].index
    
    # Procesar cada segmento
    segmentos_procesados = []
    sujeto = os.path.splitext(os.path.basename(input_filepath))[0]
    
    # Crear dinámicamente los nombres de las 250 columnas de salida
    nombres_muestras = [f'{canal_eeg}_muestra_{i}' for i in range(TAMANO_SEGMENTO)]
    
    print(f"Iniciando la segmentación de datos con solapamiento ({TAMANO_SEGMENTO} muestras)...")
    
    # Iterar sobre los índices de inicio
    for i in indices_inicio:
        
        # 1. Extraer los datos del segmento
        segmento_actual = df.iloc[i : i + TAMANO_SEGMENTO] 

        if segmento_actual.empty:
            continue
            
        # Extraer los datos de la cabecera (serán los valores en el momento del inicio)
        trial_actual = segmento_actual['trial'].iloc[0]
        stim_actual = segmento_actual['stim'].iloc[0]
        flash_actual = segmento_actual['flash'].iloc[0]

        # 2. Extraer la lista de 250 muestras del canal de EEG
        datos_eeg = segmento_actual[canal_eeg].head(TAMANO_SEGMENTO).tolist()

        # 3. Rellenar con NaNs si es el último segmento y es menor a 250 muestras
        if len(datos_eeg) < TAMANO_SEGMENTO:
            datos_eeg += [np.nan] * (TAMANO_SEGMENTO - len(datos_eeg))

        # 4. Crear el registro
        registro = {
            'sujeto': sujeto,
            'trial': trial_actual,
            'stim': stim_actual,
            'flash': flash_actual,
        }
        
        registro.update(zip(nombres_muestras, datos_eeg))
        
        segmentos_procesados.append(registro)
    
    print(f"Segmentación completada. Se generaron {len(segmentos_procesados)} segmentos de {TAMANO_SEGMENTO} muestras.")

    df_final = pd.DataFrame(segmentos_procesados)
    
        
    return df_final

# ---------------------------------------------------------------------------------------------------
# --- USO PARA ARCHIVO INDIVIDUAL ---
#%%
if __name__ == '__main__':
    # --- CONFIGURACIÓN DE ENTRADA ---
    archivo_entrada = r'7_data_real_csv/1_informacion_original/P300S08_per_sample.csv'   # MODIFICAR ACÁ PARA CAMBIAR EL SUJETO
    canal_seleccionado = 'CZ' 
    
    # --- CONFIGURACIÓN DE SALIDA ---
    guardar_resultados = True  
    carpeta_salida = f'7_data_real_csv/2_SegmentosP300_{TAMANO_SEGMENTO}_Muestras_{canal_seleccionado}/PS08' # CAMBIAR CARPETA SUJETO
    separador_salida = ',' 
    
    if os.path.exists(archivo_entrada):
        df_resultado = procesar_sujeto_p300(archivo_entrada, canal_seleccionado)
        
        if df_resultado is not None:
            
            # --- LÓGICA DE GUARDADO ---
            if guardar_resultados:
                nombre_sujeto = os.path.splitext(os.path.basename(archivo_entrada))[0]
                
                guardar_segmentos_csv(
                    df_resultado, 
                    nombre_sujeto, 
                    canal_seleccionado, 
                    carpeta_destino=carpeta_salida,
                    separador=separador_salida
                )
            
            # --- Vistas Previas ---
            print("\n--- Vista previa de los primeros 5 segmentos generados ---")
            print(df_resultado.head())
            print("\n--- Vista previa de las últimas columnas del segmento ---")
            # Muestra las columnas 'muestra_245' a 'muestra_249'
            print(df_resultado.filter(regex='(sujeto|trial|flash|_muestra_24[0-9]|_muestra_250)').head()) 
            print("\n--- Dimensiones del DataFrame Final ---")
            print(f"Filas (Segmentos): {df_resultado.shape[0]}, Columnas: {df_resultado.shape[1]}")
    else:
        print(f"\nError: No se encontró el archivo de ejemplo '{archivo_entrada}'.")
        print("Por favor, asegúrate de que el archivo CSV esté en la ruta correcta.")
# %%
