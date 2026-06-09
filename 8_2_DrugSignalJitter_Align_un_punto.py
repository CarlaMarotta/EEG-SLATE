'''
Speller con Alineación a partir de un punto con cálculo de un punto de transición
Tiene opción de selección el tramo del segmento en el que se quiere buscar el punto de transición. 
Se puede cambiar el inicio del rango en el que se busca el punto de alineación. Por ejemplo: OFFSET_PUNTO_BUSQUEDA= 100 indica
que el punto de alineación se va a buscar a partir de la muestra 100
En def identificar_puntos_alineacion_erp(segmento_data) se puede cambiar la distribución cambiando al función.  

'''

#%%
import mne
mne.set_log_level('WARNING')

import scipy.io
import numpy as np
import pandas as pd
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer 
from sklearn.svm import SVC
from mne.decoding import LinearModel
import matplotlib.pyplot as plt 


from a_mis_funciones import encontrar_punto_cambio_verosimilitud_normal_fast
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_gamma_fast
from a_mis_funciones import encontrar_punto_cambio_verosimilitud_laplace_fast
from a_mis_funciones import estandarizar_segmento


#%%
# === PARÁMETROS ===
ch_names_all = [ 'Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz'] 
canal_objetivo = 'Cz' 
ch_idx = ch_names_all.index(canal_objetivo) 
ch_names=[ canal_objetivo ] 

distribution='gamma' #'laplace' 'normal'
paso_inicial = 5
intervalo_muestras = 20
repetitions=120
tmin = 0.0
tmax = 0.8  #considera el 80% del segmento
FRECUENCIA_MUESTREO = 250 
LONGITUD_SEGMENTO_MUESTRAS = int((tmax - tmin) * FRECUENCIA_MUESTREO) + 1
TARGET_LENGTH = FRECUENCIA_MUESTREO 
OFFSET_PUNTO_BUSQUEDA= 1   #inicio de búsqueda de erp por si quiero modificar el rango de búsqueda dentro del segmento
 
APLICAR_FILTRO_NOTCH = True
APLICAR_FILTRO_PASABANDA = True

# Parámetros del filtro Notch
NOTCH_FREQ = 50.0
QUALITY_FACTOR = 30.0 
NOTCH_WIDTH = NOTCH_FREQ / QUALITY_FACTOR # ~1.67 Hz

# Parámetros del filtro Pasa-Banda
LOWCUT = 0.5
HIGHCUT = 30.0
ORDER = 4

#%% 
# ===  FUNCIONES AUXILIARES ===
def to_1d_array(x):
    """Devuelve un np.ndarray 1D a partir de Series/DataFrame/array/list."""
    if isinstance(x, pd.Series):
        return x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        return x.iloc[:, -1].to_numpy()
    else:
        return np.asarray(x).reshape(-1)

# --- Función para identificar los dos puntos de alineación en un segmento ---
def identificar_puntos_alineacion_erp(segmento_data,distribucion):
    """
    Identifica el punto de alineación del ERP en un segmento de datos
    usando las funciones importadas.
    """
    segmento = to_1d_array(segmento_data)
    
    # Estandarizar el segmento (función importada)
    segmento = estandarizar_segmento(segmento)
    
     # Selección de la función según la distribución
    dist = distribucion.lower()
    
    if dist == 'gamma':
        # La distribución Gamma requiere valores estrictamente positivos
        segmento = segmento + 1e-6
        punto_transicion = encontrar_punto_cambio_verosimilitud_gamma_fast(segmento, min_size=10,eps=1e-12,max_iter=30,tol=1e-8,graficar=False)
        
    elif dist == 'laplace':
        punto_transicion = encontrar_punto_cambio_verosimilitud_laplace_fast(segmento, min_size=10, eps_scale=1e-12, graficar=False)
        
    elif dist == 'normal':
        punto_transicion = encontrar_punto_cambio_verosimilitud_normal_fast(segmento, min_size=10, eps_var=1e-12, graficar=False)
        
    else:
        raise ValueError("Distribución no reconocida. Usa: 'normal', 'laplace' o 'gamma'.")
    
    return punto_transicion

  
#Función para drogar la señal
def DrugSignal_Random(signal, t_flash, jitter_max=30, return_positions=True):
    """
    Inserta el ERP (erp_wave) en la señal para cada evento con t_flash[:,3] == 2.
    - Ventana fija de 250 muestras a partir de t_flash[i,0] - 1.
    - El inicio del ERP se desplaza aleatoriamente entre 0 y jitter_max.
    - Se recorta el final del ERP para que no se salga de la ventana de 250 muestras.
    Si return_positions=True, devuelve también un vector con las posiciones de inicio del ERP.
    """

    seed_value = 42
    np.random.seed(seed_value)

    n = signal.shape[0]
    L = len(erp_wave)        
    ventana = FRECUENCIA_MUESTREO

    if L < ventana:
        raise ValueError(f"El ERP tiene longitud {L}, pero se esperan al menos {ventana} muestras.")

    erp_positions = np.full(t_flash.shape[0], np.nan)  # guardamos dónde se insertó el ERP

    for i in range(t_flash.shape[0]):
        if t_flash[i, 3] == 2:
            # inicio "base" de la ventana de 250 muestras
            base_start = int(t_flash[i, 0]) - 1
            base_end   = base_start + ventana

            # si la ventana se va de la señal, por ahora la salteamos (se puede refinar)
            if base_start < 0 or base_end > n:
                continue

            # jitter aleatorio entre 0 y jitter_max 
            jitter = np.random.randint(0, jitter_max + 1)

            # el ERP empieza más tarde dentro de la ventana
            start = base_start + jitter

            # longitud efectiva del ERP: recortamos el final
            erp_len_eff = ventana - jitter           # p.ej. si jitter=10 → 240 muestras
            erp_slice   = erp_wave[:erp_len_eff]     # se usa solo esta parte del ERP

            end = start + erp_len_eff                # esto siempre es ≤ base_start + 250

            signal[start:end, 0] += erp_slice * erp_size
            erp_positions[i] = start   # guardamos el índice donde empezó el ERP

    if return_positions:
        return signal, erp_positions
    else:
        return signal


#Función de gráficos
def plot_alignment_per_trial(stimepochs, stims, labels, trial=0, modo='filas'):
    """
    Para un trial dado, genera 6 figuras (una por estímulo):
      - 10 subplots con los segmentos ORIGINALES (sin alinear) del canal Cz,
        cada uno con la línea vertical en su punto de transición p_j.
      - 1 subplot adicional con el PROMEDIO ALINEADO (como en getaverageepoch),
        con la línea vertical en el punto de anclaje C (dentro de la ventana final).

    Parámetros:
      - stimepochs: objeto MNE Epochs devuelto por getstims (singleepoch)
      - stims: vector de 4200 enteros (1..12) con el identificador de estímulo
      - labels: vector de 4200 enteros (1 ó 2) con el flash (nohit/hit)
      - trial: índice del trial (0..34)
      - modo: 'filas' → Row1..Row6, 'columnas' → Col1..Col6
    """

    assert 0 <= trial < 35, "trial debe estar entre 0 y 34"

    # Rango global de índices (0..4199) correspondientes a ese trial
    start_idx = trial * repetitions
    end_idx = start_idx + repetitions

    stims_trial = stims[start_idx:end_idx]
    labels_trial = labels[start_idx:end_idx]

    # Datos epocados: shape (4200, n_channels, n_times)
    data = stimepochs.get_data()
    n_times = data.shape[2]
    x_orig = np.arange(n_times)

    # IMPORTANTE: en stimepochs, Cz es el canal 0
    canal_idx_epochs = 0

    if modo.lower() == 'filas':
        stim_ids = range(1, 7)      # Row1..Row6
        titulo_tipo = 'Filas'
    else:
        stim_ids = range(7, 13)     # Col1..Col6
        titulo_tipo = 'Columnas'

    for stim_id in stim_ids:
        # Índices locales dentro del trial donde el estímulo es stim_id
        idx_local = np.where(stims_trial == stim_id)[0]
        if idx_local.size == 0:
            continue  # por seguridad

        # Índices globales dentro de stimepochs/labels
        idx_global = start_idx + idx_local

        # Segmentos ORIGINALES de ese estímulo en ese trial, canal Cz
        segs_orig = data[idx_global, canal_idx_epochs, :]   # (Nseg, n_times)
        flash_vals = labels_trial[idx_local]                # (Nseg,)

        # --- Paso 1: calcular puntos de alineación p_j para cada segmento ---
        puntos_j_validos = []
        segmentos_validos = []
        indices_validos_local = []

        for j, seg in enumerate(segs_orig):
            subsegment = seg[OFFSET_PUNTO_BUSQUEDA:]
            p_j_rel = identificar_puntos_alineacion_erp(subsegment)

            if isinstance(p_j_rel, (int, np.integer)):
                p_j = p_j_rel + OFFSET_PUNTO_BUSQUEDA
                puntos_j_validos.append(p_j)
                segmentos_validos.append(seg)
                indices_validos_local.append(j)

        if len(puntos_j_validos) == 0:
            print(f"Trial {trial}, estímulo {stim_id}: sin puntos de alineación válidos.")
            continue

        puntos_j_validos = np.array(puntos_j_validos, dtype=int)
        segmentos_validos = np.array(segmentos_validos)
        indices_validos_local = np.array(indices_validos_local, dtype=int)
        flash_vals_valid = flash_vals[indices_validos_local]

        # --- Paso 2: ALINEAR solo para calcular el promedio (igual que en getaverageepoch) ---
        C = np.max(puntos_j_validos)  # anclaje: j más tardío

        max_distancia_derecha = 0
        for seg, p_j in zip(segmentos_validos, puntos_j_validos):
            max_distancia_derecha = max(max_distancia_derecha, len(seg) - p_j)

        aligned_len = C + max_distancia_derecha

        mat_alineada_stim = np.full((len(segmentos_validos), aligned_len),
                                    np.nan, dtype=float)

        for row, (vec, p_j) in enumerate(zip(segmentos_validos, puntos_j_validos)):
            L = len(vec)
            start_col = C - p_j
            end_col = start_col + L
            mat_alineada_stim[row, start_col:end_col] = vec

        promedio_alineado_grande = np.nanmean(mat_alineada_stim, axis=0)
        L_aligned = len(promedio_alineado_grande)

        # --- Paso 4 NUEVO: ventana final centrada según la mediana de p_j ---
        MUESTRAS_ANTES_DE_C = int(np.median(puntos_j_validos))

        START_FINAL = max(0, C - MUESTRAS_ANTES_DE_C)
        END_FINAL   = START_FINAL + LONGITUD_SEGMENTO_MUESTRAS

        # Ajuste si la ventana se pasa del final
        if END_FINAL > L_aligned:
            END_FINAL = L_aligned
            START_FINAL = END_FINAL - LONGITUD_SEGMENTO_MUESTRAS

        mean_window = promedio_alineado_grande[START_FINAL:END_FINAL]
        anchor_idx_local = C - START_FINAL   # posición de C dentro de la ventana

        x_mean = np.arange(LONGITUD_SEGMENTO_MUESTRAS)

        # --- Rango común en Y usando los segmentos ORIGINALES ---
        y_min = -40 #np.min(segs_orig)
        y_max = 40 #np.max(segs_orig)

        # --- Gráfica: N_valid segmentos originales + 1 promedio alineado ---
        n_valid = len(segmentos_validos)
        n_subplots = n_valid + 1

        fig, axes = plt.subplots(n_subplots, 1,
                                 figsize=(8, 1.8 * n_subplots),
                                 sharex=False)

        fig.suptitle(f'Trial {trial} - {titulo_tipo} - Estímulo {stim_id}', fontsize=14)

        # Subplots de segmentos ORIGINALES con su p_j
        for row, (idx_loc, p_j, flash_val) in enumerate(zip(indices_validos_local,
                                                            puntos_j_validos,
                                                            flash_vals_valid)):
            ax = axes[row]
            seg = segs_orig[idx_loc, :]
            color = 'tab:red' if int(flash_val) == 2 else 'tab:blue'

            ax.plot(x_orig, seg, color=color,
                    label=f'Segmento {idx_loc+1} (flash={int(flash_val)})')
            ax.axvline(p_j, linestyle='--', color='k', linewidth=1,
                       label=f'p_j = {p_j}')

            ax.set_ylim(y_min, y_max)
            ax.set_ylabel('Amp.')
            ax.legend(loc='upper right', fontsize=8)

        # Subplot del PROMEDIO ALINEADO
        ax_mean = axes[-1]
        ax_mean.plot(x_mean, mean_window, color='k', linewidth=2,
                     label='Promedio alineado')
        ax_mean.axvline(anchor_idx_local, linestyle='--', color='k', linewidth=1,
                        label='Punto de alineación C')

        ax_mean.set_ylim(y_min, y_max)
        ax_mean.set_xlabel('Muestra')
        ax_mean.set_ylabel('Amp.')
        ax_mean.legend(loc='upper right', fontsize=8)
        ax_mean.set_ylim(-20, 20)

        # Eje X del promedio: marcas cada 25 muestras
        ax_mean.set_xticks(x_mean[::25])
        ax_mean.set_xticklabels(x_mean[::25])

        plt.tight_layout()
        plt.show()


#%%
# === First load the template.  This is the signal that will be used to DRUG the basal EEG stream.

mat = scipy.io.loadmat('data_pseudoreal/ERPTemplate.mat')
routput = mat['routput']

erptemplate1 = routput[0][7][0][1][0][0][0][7] 

erptemplate1 = np.delete( erptemplate1, range(0,256,43),0)

erptemplate1 = erptemplate1[:, ch_idx][:, np.newaxis] 

erp_wave = erptemplate1[:, 0].reshape(-1) #ERP a incorporar en la señal

assert erp_wave.shape == (250,), f"ERP debe ser (250,), obtuve {erp_wave.shape}"



#%%
# === Now load the basal EEG stream
mat = scipy.io.loadmat('data_pseudoreal/p300-subject-26.mat')
erp_size=0.5
nombre_csv = r'12_RdosSpeller_PseudoReal\2_p300_subject_26\2_Alineacion_Un_Punto\Base_ERP_1_normal_borrar.csv'

signal_full = mat['data'][0][0][0] 
signal = signal_full[:, ch_idx][:, np.newaxis]
signal_original=signal

t_trials = mat['data'][0][0][3]
t_flash = mat['data'][0][0][4]
t_stim = mat['data'][0][0][2]
t_type = mat['data'][0][0][1]

signal,erp_positions = DrugSignal_Random(signal, t_flash, jitter_max=30, return_positions=True)

ch_types= ['eeg'] * signal.shape[1] 
ch_names_events = ch_names + ['t_stim']+ ['t_type']
ch_types_events = ch_types + ['misc'] + ['misc']

signal_events = np.concatenate([signal, t_stim, t_type],1)
info_events = mne.create_info(ch_names_events,250, ch_types_events)
eeg = mne.io.RawArray(signal_events.T, info_events)

# --- Filtro Notch ---
if APLICAR_FILTRO_NOTCH:
    print("\n--- Aplicando Filtro Notch ---")
    eeg.notch_filter(freqs=NOTCH_FREQ, notch_widths=NOTCH_WIDTH, 
                 method='iir', iir_params={'order': 4, 'ftype': 'butter'})
    print(f"Filtro Notch aplicado a {NOTCH_FREQ} Hz (width={NOTCH_WIDTH:.2f} Hz).")

# --- Filtro Pasa-Banda ---
if APLICAR_FILTRO_PASABANDA:
    print("\n--- Aplicando Filtro Pasa-Banda ---")
    # Tenga en cuenta que el código original usaba eeg.filter(1, 20).
    # Ahora usamos los parámetros LOWCUT y HIGHCUT definidos.
    eeg.filter(l_freq=LOWCUT, h_freq=HIGHCUT, method='iir', 
               iir_params={'order': ORDER, 'ftype': 'butter'})
    print(f"Filtro Pasa-Banda aplicado ({LOWCUT}-{HIGHCUT} Hz).")


event_times = mne.find_events(eeg, stim_channel='t_type')

del mat 


if (np.unique(t_flash[:,0]).shape[0] != 4200):
    u,c = np.unique( t_flash[:,0], return_counts=True)
    dup = u[c>1]
    for i in range(dup.shape[0]):
        idx = np.where( t_flash[:,0] == dup[i] )[0][0]
        t_flash[idx,0] -= 1
        t_flash[idx,1] = 1
        t_type[t_flash[idx,0]] = t_flash[idx,3]
        t_stim[t_flash[idx,0]] = t_flash[idx,2]


np.unique(t_flash[:,0]).shape
assert np.unique(t_flash[:,0]).shape[0] == 4200, 'Problem with experiment structure.  There aren''t enough events.'


# getstims y getlabels (sin cambios)
def getstims(eeg_mne, eeg_events):
    
    reject = None
    event_times = mne.find_events(eeg_events, stim_channel='t_stim',shortest_event=0, verbose=True, min_duration=0.000001, consecutive=True)
    event_id = {'Row1':1,'Row2':2,'Row3':3,'Row4':4,'Row5':5,'Row6':6,'Col1':7,'Col2':8,'Col3':9,'Col4':10,'Col5':11,'Col6':12}
    epochs = mne.Epochs(eeg_mne, event_times, event_id, tmin, tmax, proj=False,
                        baseline=None, reject=reject, preload=True,
                        verbose=True, reject_by_annotation=None)
    stims = event_times[:,-1]
    return [epochs,stims]

stimepochs, stims = getstims(eeg, eeg)


def getlabels(eeg_mne, eeg_events, event_id):
   
    reject = None
    event_times = mne.find_events(eeg_events, stim_channel='t_type', shortest_event=0, verbose=True, min_duration=0.000001, consecutive=True)
    epochs = mne.Epochs(eeg_mne, event_times, event_id, tmin, tmax, proj=False,
                        baseline=None, reject=reject, preload=True,
                        verbose=True, reject_by_annotation=None)
    labels = epochs.events[:, -1]
    return [epochs, labels]

epochs, labels = getlabels(eeg, eeg, {'first':1})
epocked = epochs.average()
epocked.plot(window_title='NoHit Averaged Signals')
 
epochs, labels = getlabels(eeg, eeg, {'second':2}) 
epocked = epochs.average()
epocked.plot(window_title='Hit Averaged Signals')

epochs, labels = getlabels(eeg, eeg, { 'first':1, 'second':2})


# Gráfico de segmentos y segmento promedio
#plot_alignment_per_trial(stimepochs, stims, labels, trial=0, modo='filas')
                         
# Average classification x trial (unbalanced)
# Determinación de la verdad fundamental (hlbls)
hlbls = []
hpreds = []
classlabels=np.asarray([])
for trial in range(0,35):
    
    a=np.zeros((12*10,2)) 
    a[:,0] = stims[0+120*trial:0+120*trial+120] 
    a[:,1] = labels[0+120*trial:0+120*trial+120] 

    b=np.zeros((12,1)) 

    for i in range(1,13):
        b[i-1] = np.unique(a[a[:,0]==i,1])

    for i in range(0,6): 
        if (b[i]==2):
            r = i+1 

    for i in range(6,12): 
        if (b[i]==2):
            c = i+1 

    classlabels = np.append( classlabels, b )

    assert (r!=0 and c!=0), 'Error %d,%d' % (r,c) 
    hlbls.append( (r,c) ) 


def SpellMeLetter(row, col):
    spellermatrix = [ ['A','B','C','D','E','F'],
                      [ 'G','H','I','J','K','L'],
                      [ 'M','N','O','P','Q','R'],
                      [ 'S','T','U','V','W','X'],
                      [ 'Y','Z','1','2','3','4'],
                      [ '5','6','7','8','9','_'] ]

    return spellermatrix[row-1][col-1-6]

for i in range(0,35):
    print(SpellMeLetter(hlbls[i][0],hlbls[i][1]),end='')
print()


# Promedio con ALineación
def getaverageepoch(singleepoch):
    '''
    Construye las épocas promediadas por estímulo, utilizando ALINEACIÓN DINÁMICA
    basada en el punto de alineación (p_j) para evitar recortes y centrar óptimamente.
    '''
    epochs_data = None 
    
    all_stims = [
        'Row1', 'Row2', 'Row3', 'Row4', 'Row5', 'Row6', 
        'Col1', 'Col2', 'Col3', 'Col4', 'Col5', 'Col6'
    ]
    
    # 2. Iterar por TRIAL y Estímulo para ALINEAR y PROMEDIAR
    for trial in range(0,35):
        start_idx = repetitions * trial
        end_idx = start_idx + repetitions
        epochstrial = singleepoch[start_idx:end_idx] 
        
        epoch_averages = []
        
        for stim_name in all_stims:
            # Obtiene los 10 segmentos individuales para este Trial/Stim. Forma: (N_stim, N_canales, N_muestras)
            individual_epochs = epochstrial[stim_name].get_data()[:, 0, :] # Forma (10, 250) (asumiendo 1 canal y 250 muestras)
            N_segmentos = individual_epochs.shape[0] 
            puntos_j_validos = []
            segmentos_validos = []

            # --- PASO 1: Identificar puntos de alineación (p_j) y segmentar ---
           
            for k in range(N_segmentos):
                segment_data = individual_epochs[k, :] 
                subsegment = segment_data[OFFSET_PUNTO_BUSQUEDA:]
                
                # Obtener el punto de alineación 'j' para este segmento
                #p_j = identificar_puntos_alineacion_erp(segment_data)
                p_j_rel = identificar_puntos_alineacion_erp(subsegment,distribucion=distribution)
                
                # Validación simple del punto de alineación
                if isinstance(p_j_rel, (int, np.integer)):
                    p_j = p_j_rel + OFFSET_PUNTO_BUSQUEDA
                    puntos_j_validos.append(p_j)
                    segmentos_validos.append(segment_data)
            
            # Si no hay puntos válidos, rellenar con NaN y pasar al siguiente grupo
            if not puntos_j_validos:
                average_aligned = np.full(LONGITUD_SEGMENTO_MUESTRAS, np.nan)  #se reemplaza LONGITUD_FINAL
                epoch_averages.append(average_aligned)
                continue
            
            puntos_j_validos = np.array(puntos_j_validos, dtype=int)
            
            # --- PASO 2: Determinar anclaje dinámico (C) y longitud de la matriz ---
            
            C = np.max(puntos_j_validos) # Anclaje C: el j más tardío
                        
            # max_distancia_derecha: distancia máxima desde j hasta el final del segmento (L-j)
            max_distancia_derecha = 0
            for seg, p_j in zip(segmentos_validos, puntos_j_validos):
                max_distancia_derecha = max(max_distancia_derecha, len(seg) - p_j)
                
            aligned_len = C + max_distancia_derecha 
            
            # --- PASO 3: Alinear y llenar la matriz dinámica ---
            mat_alineada_stim = np.full((len(segmentos_validos), aligned_len), np.nan, dtype=float)

            for k, (vec, p_j) in enumerate(zip(segmentos_validos, puntos_j_validos)):
                L = len(vec)
                start_col = C - p_j 
                end_col = start_col + L
                
                # Insertar el segmento en la matriz grande, alineando 'j' al índice C
                mat_alineada_stim[k, start_col:end_col] = vec
            
            # Promediar los segmentos ALINEADOS en la matriz dinámica
            promedio_alineado_grande = np.nanmean(mat_alineada_stim, axis=0)
            L_aligned = len(promedio_alineado_grande)

           
            # --- PASO 4: Ventana final centrada en el punto fisiológico medio ---
            MUESTRAS_ANTES_DE_C = int(np.median(puntos_j_validos))

            START_FINAL = max(0, C - MUESTRAS_ANTES_DE_C)
            END_FINAL   = START_FINAL + LONGITUD_SEGMENTO_MUESTRAS

            # Ajuste para no salir de rango si falta señal al final
            if END_FINAL > L_aligned:
                END_FINAL = L_aligned
                START_FINAL = END_FINAL - LONGITUD_SEGMENTO_MUESTRAS

            # Extraer promedio alineado final
            promedio_final = promedio_alineado_grande[START_FINAL:END_FINAL]

            # Seguridad (no debería fallar)
            assert len(promedio_final) == LONGITUD_SEGMENTO_MUESTRAS, "Error al ventanear promedio alineado"

            
            
            average_aligned = promedio_final # Resultado de 250 muestras
            epoch_averages.append(average_aligned) 
        
        # 3. Construir la matriz de 420 ERPs promediados y ALINEADOS
        epoch_averages_array = np.array(epoch_averages)
                
        if (trial==0):
            epochs_data = epoch_averages_array
        else:
            epochs_data = np.concatenate((epochs_data, epoch_averages_array), axis=0)
            
    # 1. Ajustar el formato de datos: (n_epochs, 1 canal, n_samples)
    epochs_data = epochs_data[:, np.newaxis, :]
    events = np.array([np.arange(len(epochs_data)), np.zeros(len(epochs_data)), classlabels])
    events = events.T
    events = events.astype(int)

    # 3. Definir el diccionario event_id para MNE
    event_id = { 'first':1, 'second':2 }
    
    # 4. Crear el objeto Info (variables globales: ch_names, FRECUENCIA_MUESTREO)
    info = mne.create_info(ch_names, FRECUENCIA_MUESTREO, ch_types=['eeg']) 
    
    # 5. Crear el objeto MNE EpochsArray (variable global: tmin)
    custom_epochs = mne.EpochsArray(epochs_data, info, events, tmin, event_id) 
            
    return custom_epochs # Devuelve la matriz final de ERPs promediados y alineados


custom_epochs = getaverageepoch(stimepochs)

import gc
del stimepochs
del eeg
del signal
del signal_events
gc.collect()


# EXPORTACIÓN A CSV DE CUSTOM_EPOCHS
print('\n--- Guardando Custom Epochs a CSV ---')

data_export = custom_epochs.get_data()[:, 0, :] 

# Generar Metadatos
n_trials = 35
n_stims = 12
trial_ids = np.repeat(np.arange(1, n_trials + 1), n_stims)
stim_ids = np.tile(np.arange(1, n_stims + 1), n_trials)

columnas_meta = ['Trial', 'Stim', 'Class']
columnas_samples = [f'sample_{i}' for i in range(data_export.shape[1])]
columnas_totales = columnas_meta + columnas_samples

meta_data = np.stack([trial_ids, stim_ids, classlabels], axis=1) 
full_data = np.concatenate([meta_data, data_export], axis=1)

df_export = pd.DataFrame(full_data, columns=columnas_totales)


df_export.to_csv(nombre_csv, index=False)
print(f"Archivo guardado exitosamente: {nombre_csv}")


print('Performance Classification of Averaged Epochs (SVM no lineal)')

imputer = SimpleImputer(missing_values=np.nan, strategy='constant', fill_value=0)

# SVM NO LINEAL: kernel RBF + Class Weight Balanced
clf = SVC(
    kernel='rbf',
    probability=True,
    C=1.0,
    gamma='scale',
    class_weight='balanced', 
    random_state=0
)

training = range(0,180)
test = range(180,420)

# --- MODIFICACIÓN: CARGAR DATOS DESDE CSV EN LUGAR DE OBJETO MEMORIA ---
print("Cargando datos para clasificación desde 'custom_epochs_aligned.csv'...")
df_loaded = pd.read_csv(nombre_csv)

# 1. Extraer Labels (asegurar consistencia con lo leído)
classlabels = df_loaded['Class'].to_numpy()

# 2. Extraer Datos EEG (Columnas sample_X)
cols_muestras = [col for col in df_loaded.columns if col.startswith('sample_')]
eeg_data = df_loaded[cols_muestras].to_numpy()

# 3. Recortar si es necesario (ej: 0 a 201)
eeg_data = eeg_data[:, 0:201]

X = imputer.fit_transform(eeg_data)
 
cf = clf.fit(X[training], classlabels[training])

# --- PREDICCION CON RANKING ---
scores_test = clf.decision_function(X[test]) 

# Vector 1D de scores
classpreds = np.zeros(420) 
classpreds[test] = scores_test

hpreds = []

for trial in range(15,35):
    # --- FILA (rows) ---
    r = np.argmax(classpreds[trial*12+0 : trial*12+6]) + 1

    # --- COLUMNA (columns) ---
    c = np.argmax(classpreds[trial*12+6 : trial*12+12]) + 1

    hpreds.append((r,c))

 
print("Frase Predicha: ", end='')
for i in range(15,35):
    print(SpellMeLetter(hpreds[i-15][0],hpreds[i-15][1]),end='')
print()



#target_names = ['nohit', 'hit']
y_pred_binary = clf.predict(X[test])

report = classification_report(classlabels[test], y_pred_binary) #, target_names=target_names)
print(report)
cm = confusion_matrix(classlabels[test], y_pred_binary)
print (cm)
cm_normalized = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
acc=(cm[0,0]+cm[1,1])*1.0/(np.sum(cm))
print(f"Accuracy Binario: {acc}")


