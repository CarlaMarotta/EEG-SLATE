'''
OBJETIVO => SOLO VER PROMEDIOS EN FORMA GRÁFICA

partir de la base de datos con los segmentos correspondientes a 1 canal, calcular el 
segmento promedio por sujeto, trial y stim SIN ALINEACIÓN y GRAFICAR

OJO!!!  => CAMBIAR LA CARPETA DE SALIDA PARA QUE NO SE PISEN LOS RESULTADOS SI SE CAMBIA ALGÚN PARÁMETRO

'''
         
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from scipy.signal import butter, filtfilt, iirnotch 
import math

# %%
# --- CONFIGURACIÓN GLOBAL Y DE PRE-PROCESAMIENTO ---

FS = 250  # Frecuencia de muestreo (Hz)
TIEMPO_MUESTRAS = np.linspace(0, (FS - 1) / FS, FS) * 1000
APLICAR_FILTRO_NOTCH = True
APLICAR_FILTRO_PASABANDA = True
RECHAZAR_ARTEFACTOS = False 

# Parámetros del filtro Notch
NOTCH_FREQ = 50.0  # Frecuencia a eliminar (50 Hz para Europa/Argentina, 60 Hz para USA)
QUALITY_FACTOR = 30.0  # Factor de calidad, controla qué tan "estrecho" es el filtro

# Parámetros del filtro Pasa-Banda
LOWCUT = 0.5
HIGHCUT = 30.0
ORDER = 4

# Parámetro del rechazo de artefactos
UMBRAL_AMPLITUD = 80.0

# %%
# FUNCIÓN DE GRAFICACIÓN 
def graficar_stim_grid_flexible(df_wide: pd.DataFrame, canal_eeg: str, output_dir: Path):
    """
    Genera y guarda gráficos en formato grid (layout flexible) directamente desde
    el DataFrame en formato ancho, para cada combinación de Sujeto y Trial.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    columnas_eeg = [col for col in df_wide.columns if col.startswith(f'{canal_eeg}_muestra_')]
    if not columnas_eeg:
        print("Error en graficación: No se encontraron columnas de muestras.")
        return

    grupos_sujeto_trial = df_wide.groupby(['sujeto', 'trial'])
    print(f"\nGenerando {len(grupos_sujeto_trial)} gráficos (uno por Sujeto y Trial, layout flexible)...")

    for (sujeto, trial), subset in grupos_sujeto_trial:
        stims_unicos = sorted(subset['stim'].unique())
        n = len(stims_unicos)
        if n == 0:
            print(f"  [Sujeto {sujeto} • Trial {trial}] Sin stims para graficar. Salteando.")
            continue

        cols = min(4, n)
        rows = math.ceil(n / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()

        for i, stim in enumerate(stims_unicos):
            ax = axes[i]
            fila_promedio = subset.loc[subset["stim"] == stim]
            if fila_promedio.empty:
                ax.set_title(f"Stim {int(stim)} (Sin datos)", fontsize=10)
                ax.grid(True, alpha=0.3)
                # Límites y referencias aun sin datos
                ax.set_ylim(-30, 30)
                ax.axhline(30, color='gray', linestyle='--', linewidth=0.8)
                ax.axhline(-30, color='gray', linestyle='--', linewidth=0.8)
                continue

            fila_promedio = fila_promedio.iloc[0]
            valores_eeg = fila_promedio[columnas_eeg].values.astype(float)

            # Eje X
            try:
                x_vals = TIEMPO_MUESTRAS
                if len(x_vals) != len(valores_eeg):
                    x_vals = np.arange(len(valores_eeg))
            except NameError:
                x_vals = np.arange(len(valores_eeg))

            fl = int(fila_promedio["flash"])
            color = 'orangered' if fl == 2 else 'dodgerblue'
            ax.plot(x_vals, valores_eeg, lw=1.5, color=color)

            flash_label = 'Target' if fl == 2 else 'Non-Target'
            ax.set_title(f"Stim {int(stim)} • {flash_label}", fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color='black', linewidth=0.5)
            if np.any(np.isclose(x_vals, 0)):
                ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)

            # Referencias ±30 µV y límites fijos
            ax.axhline(30, color='gray', linestyle='--', linewidth=0.8)
            ax.axhline(-30, color='gray', linestyle='--', linewidth=0.8)
            ax.set_ylim(-30, 30)

        # Apagar ejes sobrantes
        for j in range(n, len(axes)):
            axes[j].axis('off')

        # Etiquetas solo en bordes
        for idx, ax in enumerate(axes[:n]):
            if idx // cols == rows - 1:
                ax.set_xlabel("Tiempo (ms)")
            if idx % cols == 0:
                ax.set_ylabel(f"Amplitud ({canal_eeg}) [µV]")

        fig.suptitle(f"Sujeto {sujeto} • Trial {trial} • Canal {canal_eeg}", fontsize=14)
        nombre_archivo = f"Grid_{sujeto}_Trial_{trial}_{canal_eeg}.png"
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(output_dir / nombre_archivo)
        plt.close(fig)
    print(f"Gráficos de grid guardados en: {output_dir.resolve()}")



# %%
# FUNCIÓN PRINCIPAL DE CÁLCULO
def calcular_promedios_erp_wide(filepath: Path, carpeta_destino, canal_eeg: str = 'CZ', graficar: bool = True) -> pd.DataFrame:
    """
    Carga la base de datos, aplica pre-procesamiento opcional (filtro y/o
    rechazo de artefactos) y calcula el promedio de la señal EEG (ERP).
    """
    if not filepath.exists():
        print(f"Error: No se encontró el archivo en la ruta: {filepath.resolve()}"); return None
    try:
        df = pd.read_csv(filepath, sep=',')
        print(f"Datos cargados exitosamente. Se encontraron {len(df)} segmentos iniciales.")
    except Exception as e:
        print(f"Error al cargar el archivo CSV: {e}"); return None
    
    # 1. IDENTIFICACIÓN DE COLUMNAS
    columnas_eeg = [col for col in df.columns if col.startswith(f'{canal_eeg}_muestra_')]
    if not columnas_eeg:
        print(f"Error: No se encontraron columnas de muestras para el canal '{canal_eeg}'."); return None
           
    # --- Filtrado Notch ---
    if APLICAR_FILTRO_NOTCH:
        print("\n--- Aplicando Filtro Notch ---")
        b_notch, a_notch = iirnotch(NOTCH_FREQ, QUALITY_FACTOR, FS)
        
        eeg_notch_filtrado = df[columnas_eeg].apply(
            lambda row: filtfilt(b_notch, a_notch, row),
            axis=1, result_type='expand'
        )
        eeg_notch_filtrado.columns = columnas_eeg
        df[columnas_eeg] = eeg_notch_filtrado
        print(f"Filtro Notch aplicado a {NOTCH_FREQ} Hz.")

    # --- Filtro Pasa-Banda ---
    if APLICAR_FILTRO_PASABANDA:
        print("\n--- Aplicando Filtro Pasa-Banda ---")
        def butter_bandpass(lowcut, highcut, fs, order=5):
            nyq = 0.5 * fs
            low, high = lowcut / nyq, highcut / nyq
            b, a = butter(order, [low, high], btype='band')
            return b, a
        
        b_bp, a_bp = butter_bandpass(LOWCUT, HIGHCUT, FS, order=ORDER)
        
        eeg_filtrado = df[columnas_eeg].apply(
            lambda row: filtfilt(b_bp, a_bp, row),
            axis=1, result_type='expand'
        )
        eeg_filtrado.columns = columnas_eeg
        df[columnas_eeg] = eeg_filtrado
        print(f"Filtro Pasa-Banda aplicado ({LOWCUT}-{HIGHCUT} Hz).")

    # --- PASO 3: Rechazo de Artefactos por Amplitud ---
    if RECHAZAR_ARTEFACTOS:
        print("\n--- Aplicando Rechazo de Artefactos por Amplitud ---")
        segmentos_antes = len(df)
        max_vals = df[columnas_eeg].max(axis=1)
        min_vals = df[columnas_eeg].min(axis=1)
        condicion_mantener = (max_vals < UMBRAL_AMPLITUD) & (min_vals > -UMBRAL_AMPLITUD)
        df = df[condicion_mantener]
        segmentos_despues = len(df)
        print(f"Umbral de rechazo: +/- {UMBRAL_AMPLITUD} µV.")
        print(f"Segmentos descartados: {segmentos_antes - segmentos_despues}")
        print(f"Segmentos restantes: {segmentos_despues}")
    
    
    # 2. CÁLCULO DE PROMEDIOS 
    df_filtrado = df[(df['stim'] >= 1) & (df['stim'] <= 12)].copy()
    columnas_agrupacion = ['sujeto', 'trial', 'stim', 'flash']
    df_promedios_wide = df_filtrado.groupby(columnas_agrupacion)[columnas_eeg].mean().reset_index()

    # 3. EXPORTACIÓN DEL RESULTADO
    
    output_filepath = carpeta_destino / f"ERP_Promediado_Wide_{canal_eeg}.csv" 
    output_filepath.parent.mkdir(parents=True, exist_ok=True)
    df_promedios_wide.to_csv(output_filepath, index=False, sep=',')

    print("\n========================================================")
    print(f"✅ Cálculo de Promedios por Época (ERP) finalizado.")
    print(f"Archivo promediado (formato ancho) guardado en: {output_filepath.resolve()}")
    print(f"Total de épocas promediadas: {len(df_promedios_wide)}")
    print("========================================================")
    
    # 4. GRAFICACIÓN
    if graficar:
        graficar_output_dir = carpeta_destino 
        graficar_stim_grid_flexible(df_promedios_wide, canal_eeg, graficar_output_dir)

    return df_promedios_wide

# %%
# BLOQUE DE EJECUCIÓN PRINCIPAL (CON CONTROL DE GRÁFICO DE EJEMPLO)
if __name__ == '__main__':
    
    RUTA = Path(r'7_data_real_csv\2_SegmentosP300_250_Muestras_CZ')
    ARCHIVO = RUTA / r'PS08/segmentos_P300S08_per_sample_CZ_Mod.csv' 
    carpeta_destino = Path(r'14_Rdos_Promedio_Real/PS08') 
    
    GRAFICAR = True
    MOSTRAR_EJEMPLO = False # <--- Deja esto en True para ver el gráfico
    
    CANAL_PROCESADO = 'CZ'   #esto es un dato porque ya viene en el archivo que se levanta
    SUJETO_A_GRAFICAR = 'P300S01' 
    TRIAL_A_GRAFICAR = 1
     
    df_erp_wide = calcular_promedios_erp_wide(ARCHIVO,carpeta_destino, CANAL_PROCESADO, GRAFICAR)
    
    if df_erp_wide is not None and MOSTRAR_EJEMPLO:
        
        # Asignar los valores fijos
        ejemplo_sujeto = SUJETO_A_GRAFICAR
        ejemplo_trial = TRIAL_A_GRAFICAR
        
        print(f"\nMostrando un gráfico de ejemplo: Sujeto {ejemplo_sujeto}, Trial {ejemplo_trial}...")

        # Filtrar el subconjunto
        subset_ejemplo = df_erp_wide[(df_erp_wide['sujeto'] == ejemplo_sujeto) & (df_erp_wide['trial'] == ejemplo_trial)]
        
        if subset_ejemplo.empty:
            print(f"⚠️ No se encontraron datos promediados para Sujeto {ejemplo_sujeto} y Trial {ejemplo_trial}.")
        else:
            fig, axes = plt.subplots(3, 4, figsize=(14, 8), sharex=True, sharey=True)
            axes = axes.ravel() 
            columnas_eeg = [col for col in df_erp_wide.columns if col.startswith(f'{CANAL_PROCESADO}_muestra_')]
            
            for i, s in enumerate(range(1, 13)):
                ax = axes[i]
                fila_promedio = subset_ejemplo[subset_ejemplo["stim"] == s]
                
                if not fila_promedio.empty:
                    valores_eeg = fila_promedio[columnas_eeg].values[0]
                    
                    fl = fila_promedio["flash"].iloc[0]
                    color = 'orangered' if fl == 2 else 'dodgerblue'
                    ax.plot(TIEMPO_MUESTRAS, valores_eeg, lw=1.5, color=color)
                    flash_label = 'Target' if int(fl) == 2 else 'Non-Target'
                    ax.set_title(f"Stim {s} • {flash_label}", fontsize=10)
                    
                ax.grid(True, alpha=0.3)
                ax.axhline(0, color='black', linewidth=0.5)
                ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
                
                # CORRECCIÓN DE ERROR APLICADA TAMBIÉN AQUÍ
                if i >= 8: ax.set_xlabel("Tiempo (ms)")
                if i % 4 == 0: ax.set_ylabel(f"Amplitud ({CANAL_PROCESADO})")
                    
            fig.suptitle(f"Sujeto {ejemplo_sujeto} • Trial {ejemplo_trial} • Canal {CANAL_PROCESADO} (EJEMPLO)", fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show() # Mostrar el gráfico de ejemplo en pantalla


# %%
