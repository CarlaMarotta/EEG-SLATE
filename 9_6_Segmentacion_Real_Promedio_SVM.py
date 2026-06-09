'''
OBJETIVO => IDENTIFICAR LETRAS A PARTIR DE UN SPELLER CON SVM SIN ALINEACIÓN DE SEGMENTOS

 Sirve para cualquier método de alineación porque levanta la información ya promediada

OJO!!!  => el path y el archivo que se quiere utilizar 

'''

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
# Estas librerías ya no son necesarias si cargas los promedios pre-filtrados:
# from scipy.signal import butter, filtfilt, iirnotch 
# import math
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

#%%
# --- CONFIGURACIÓN GLOBAL ---
FS = 250 # Frecuencia de muestreo (Hz)
TIEMPO_MUESTRAS = np.linspace(0, (FS - 1) / FS, FS) * 1000


# FUNCIÓN AUXILIAR: Mapeo de la matriz del speller
def SpellMeLetter(row, col):
    spellermatrix = [ ['A','B','C','D','E','F'],
                      [ 'G','H','I','J','K','L'],
                      [ 'M','N','O','P','Q','R'],
                      [ 'S','T','U','V','W','X'],
                      [ 'Y','Z','1','2','3','4'],
                      [ '5','6','7','8','9','_'] ]
    # Columna (col) es de 7 a 12 para el índice 0 a 5
    return spellermatrix[row-1][col-7]

    
# FUNCIÓN DE CLASIFICACIÓN CON SVM SOBRE ERP PROMEDIADOS (SE MANTIENE INTACTA)

def clasificar_svm_erp(df_promedios: pd.DataFrame, canal_eeg: str):
    
    print('\n--- 🧠 Clasificación P300 con SVM sobre ERP Promediados ---')
    
    # 1. Extracción de características
    columnas_eeg = [col for col in df_promedios.columns if col.startswith(f'{canal_eeg}_muestra_')]
    
    # X: Los datos de la onda ERP. Y: La etiqueta (1 o 2).
    X = df_promedios[columnas_eeg].values
    classlabels = df_promedios['flash'].values
    
    # 2. Selección de la ventana característica
    X = X[:, 0:250] 
    
    # 3. Ground Truth (hlbls) - Se necesita para la precisión a nivel de letra
    hlbls = [] 
    unique_trials = sorted(df_promedios['trial'].unique())
    
    for trial in unique_trials:
        subset = df_promedios[df_promedios['trial'] == trial]
        
        # Encontramos la fila y columna Target (donde 'flash' es 2)
        r, c = 0, 0
        
        # Stims 1-6 (Filas)
        if 2 in subset.loc[(subset['stim'] >= 1) & (subset['stim'] <= 6), 'flash'].values:
            r = subset.loc[(subset['stim'] >= 1) & (subset['stim'] <= 6) & (subset['flash'] == 2), 'stim'].iloc[0]
        
        # Stims 7-12 (Columnas)
        if 2 in subset.loc[(subset['stim'] >= 7) & (subset['stim'] <= 12), 'flash'].values:
            c = subset.loc[(subset['stim'] >= 7) & (subset['stim'] <= 12) & (subset['flash'] == 2), 'stim'].iloc[0]
        
        assert (r!=0 and c!=0), f'Error en Trial {trial}: Fila/Columna Target no encontrada.'
        hlbls.append( (r,c) ) 

    # 4. Configuración del SVM y Split de Entrenamiento/Prueba
    imputer = SimpleImputer(missing_values=np.nan, strategy='constant', fill_value=0)
    clf = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale', random_state=0, class_weight='balanced')

    # Tu código original asume 15 trials de entrenamiento (15 * 12 = 180 ERPs)
    training_split_trials = 15 
    training_split_idx = training_split_trials * 12 
    n_erps = len(classlabels)
    
    training = range(0, training_split_idx)
    test = range(training_split_idx, n_erps) 
    
    # Imputación y Entrenamiento
    X_imputado = imputer.fit_transform(X)
    clf.fit(X_imputado[training], classlabels[training])

    # 5. PREDICCIÓN DE VALORES DE FUNCIÓN (EN LUGAR DE PROBABILIDADES)
    scores_test = clf.decision_function(X_imputado[test])
    # Para binario, scores_test es un vector 1D con la distancia al hiperplano

    print("Clases del modelo SVM:", clf.classes_) 

    # 6. Reconstrucción de Predicciones de Letra (hpreds)
    hpreds = []
    trials_test = unique_trials[training_split_trials:]
    
    for i, trial in enumerate(trials_test):
        start_idx = i * 12
        end_idx = (i + 1) * 12
        
        # Usamos los valores de la función de decisión en vez de probs
        trial_scores = scores_test[start_idx:end_idx]
        
        # 6.1 Decisión Final de Letra
        # Fila: np.argmax de los 6 primeros valores + 1 (stims 1-6)
        r_index = np.argmax(trial_scores[0:6]) 
        r = r_index + 1
        
        # Columna: np.argmax de los 6 siguientes valores + 7 (stims 7-12)
        c_index = np.argmax(trial_scores[6:12]) 
        c = c_index + 7
        
        hpreds.append((r, c))

    # 7. Resultados y Métricas
    hlbls_test = hlbls[training_split_trials:]
    
    print('\n--- Resultados de Predicción (Target Letter) ---')
    print('Letra Verdadera (Test):', end=' ')
    for true_val in hlbls_test:
        print(SpellMeLetter(true_val[0], true_val[1]), end='')
    print()
    
    print('Letra Predicha (Test):', end=' ')
    for pred_val in hpreds:
        print(SpellMeLetter(pred_val[0], pred_val[1]), end='')
    print()

    # Métricas de Desempeño
    print('\n--- Métricas de Desempeño (ERPs Promediados) ---')
    target_names = ['Non-Target (1)', 'Target (2)']
    y_pred_test = clf.predict(X_imputado[test])
    
    report = classification_report(classlabels[test], y_pred_test, target_names=target_names)
    print(report)
    
    cm = confusion_matrix(classlabels[test], y_pred_test )
    print("\nMatriz de Confusión (Confusion Matrix):")
    print(cm)

    acc=(cm[0,0]+cm[1,1])*1.0/(np.sum(cm))
    print(f"Accuracy (ERP): {acc:.4f}")
    
    aciertos_letra = sum(1 for true_val, pred_val in zip(hlbls_test, hpreds) if true_val == pred_val)
    accuracy_letra = aciertos_letra / len(hlbls_test)
    
    print(f"\nAccuracy a Nivel de Letra (Trial): {accuracy_letra:.4f} ({aciertos_letra}/{len(hlbls_test)} correctos)")


    
# %%
# BLOQUE DE EJECUCIÓN PRINCIPAL 
if __name__ == '__main__':
    
    # --- CONFIGURACIÓN DE ENTRADA (Apuntando al archivo de promedios PRECALCULADOS) ---
    CANAL_PROCESADO = 'CZ' 
    
    # 1. Definición de la RUTA DEL ARCHIVO DE PROMEDIOS (Usamos barras / para portabilidad)
    RUTA_BASE = Path('17_Rdos_Promedio_Real_Alineado_UnPunto_Gamma/PS02')
    ARCHIVO_PROMEDIOS_PRECALCULADOS = RUTA_BASE / f"ERP_Promediado_Wide_CZ.csv" 
    
    # 2. Carga directa de los ERPs Promediados (El set de datos final para el SVM)
    try:
        df_erps_promediados = pd.read_csv(ARCHIVO_PROMEDIOS_PRECALCULADOS, sep=',')
        df_erps_promediados.columns = df_erps_promediados.columns.str.strip() # Limpieza de nombres de columna
        
        # Verificación rápida del formato esperado
        print(f"✅ Datos de ERPs promediados cargados exitosamente. Total de ERPs: {len(df_erps_promediados)}")
        print(f"Se espera un total de 420 ERPs (35 trials * 12 estímulos).")
        
    except FileNotFoundError:
        print(f"🚨 ERROR: El archivo no se encontró en la ruta: {ARCHIVO_PROMEDIOS_PRECALCULADOS.resolve()}")
        df_erps_promediados = None
    except Exception as e:
        print(f"🚨 ERROR al cargar el CSV: {e}")
        df_erps_promediados = None
    
    # 3. Clasificar el ERP Promediado
    if df_erps_promediados is not None:
        print(f"Iniciando clasificación con {len(df_erps_promediados)} ERPs promediados.")
        clasificar_svm_erp(df_erps_promediados, CANAL_PROCESADO)
    else:
        print("No se pudo iniciar la clasificación debido a errores en la carga de datos.")

# %%