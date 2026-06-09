
'''
Se trata del template original "DrugSignal.py" solo que adaptado 
para que haga uso solo de un canal y permita incorporar demoras aleatorias
en la inclusión del erp.
'''


#%%
import mne
mne.set_log_level('WARNING')

import scipy.io
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer 
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

#%%
# === Parámetros
ch_names_all = [ 'Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz']  #Canales disponibles
canal_objetivo = 'Cz' 
ch_idx = ch_names_all.index(canal_objetivo)  #ubicación del canal objetivo
ch_names=[ canal_objetivo ]  #lista con los canales objetivos. En este caso es solo uno.

FRECUENCIA_MUESTREO=250

tmin = 0.0
tmax = 0.80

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
# === Funciones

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
    L = len(erp_wave)        # debería ser 250
    ventana = 250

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

            # jitter aleatorio entre 0 y jitter_max (incluido)
            jitter = np.random.randint(0, jitter_max + 1)

            # el ERP empieza más tarde dentro de la ventana
            start = base_start + jitter

            # longitud efectiva del ERP: recortamos el final
            erp_len_eff = ventana - jitter           # p.ej. si jitter=10 → 240 muestras
            erp_slice   = erp_wave[:erp_len_eff]     # usamos solo esta parte del ERP

            end = start + erp_len_eff                # esto siempre es ≤ base_start + 250

            signal[start:end, 0] += erp_slice * erp_size
            erp_positions[i] = start   # guardamos el índice donde empezó el ERP

    if return_positions:
        return signal, erp_positions
    else:
        return signal
    
#Si quiero ver gráficamente cómo quedaron los segmentos
def DrugSignal_RandomGrafico(signal,t_flash, jitter_max=30, plot_debug=False,max_plots=20):
    """
    Inserta el ERP (erp_wave) en la señal para cada evento con t_flash[:,3] == 2.
    
    - Ventana fija de 250 muestras a partir de t_flash[i,0] - 1.
    - El inicio del ERP se desplaza aleatoriamente entre 0 y jitter_max.
    - Se recorta el final del ERP para que no se salga de la ventana de 250 muestras.
    
    Si plot_debug=True, grafica para los primeros `max_plots` eventos con flash==2:
        segmento original vs segmento drogado (canal 0).
    """

    seed_value = 42
    np.random.seed(seed_value)

    n = signal.shape[0]
    ventana = 250          # tamaño fijo de ventana
    L = len(erp_wave)      # longitud del ERP

    if L < ventana:
        raise ValueError(f"El ERP tiene longitud {L}, pero se esperan al menos {ventana} muestras.")

    # Para debug/graficación
    debug_orig_segments = []
    debug_drug_segments = []
    debug_inicio_rel = []   # posición relativa del inicio del ERP dentro de la ventana
    debug_indices = []      # índice i en t_flash de cada gráfico

    for i in range(t_flash.shape[0]):
        if t_flash[i, 3] == 2:
            # Inicio base de la ventana de 250 muestras
            base_start = int(t_flash[i, 0]) - 1
            base_end   = base_start + ventana

            # Si la ventana se va de rango, por ahora la salteamos
            if base_start < 0 or base_end > n:
                continue

            # Si vamos a graficar este evento, guardamos el segmento original
            if plot_debug and len(debug_orig_segments) < max_plots:
                seg_orig = signal[base_start:base_end, 0].copy()

            # Jitter aleatorio entre 0 y jitter_max (incluido)
            jitter = np.random.randint(0, jitter_max + 1)

            # El ERP empieza más tarde dentro de la ventana
            start = base_start + jitter

            # Longitud efectiva del ERP: recortamos el final para que no supere la ventana
            erp_len_eff = ventana - jitter              # ej. jitter=10 → 240 muestras
            erp_slice   = erp_wave[:erp_len_eff]        # se usa solo esa parte

            end = start + erp_len_eff                   # siempre ≤ base_start + 250

            # Insertamos el ERP en el canal 0
            signal[start:end, 0] += erp_slice * erp_size

            # Si estamos en modo debug, guardamos también el segmento drogado
            if plot_debug and len(debug_orig_segments) < max_plots:
                seg_drug = signal[base_start:base_end, 0].copy()
                debug_orig_segments.append(seg_orig)
                debug_drug_segments.append(seg_drug)
                debug_inicio_rel.append(jitter)    # dentro de la ventana, el inicio está en 'jitter'
                debug_indices.append(i)

    # Si hay que graficar:
    if plot_debug and len(debug_orig_segments) > 0:
        n_plots = len(debug_orig_segments)
        cols = 2
        rows = int(np.ceil(n_plots / cols))

        plt.figure(figsize=(6*cols, 4*rows))

        x = np.arange(ventana)  # eje en muestras

        for k in range(n_plots):
            ax = plt.subplot(rows, cols, k+1)
            ax.plot(x, debug_orig_segments[k], label="Original", alpha=0.7)
            ax.plot(x, debug_drug_segments[k], label="Drogado", alpha=0.7)

            # línea vertical donde empieza el ERP dentro de la ventana
            ax.axvline(debug_inicio_rel[k],
                       linestyle='--',
                       label='Inicio ERP')

            #ax.set_title(f'Flash idx={debug_indices[k]} (flash==2)')
            i = debug_indices[k]
            stim_id = int(t_flash[i, 2])

            if stim_id <= 6:
                tipo = f"Fila {stim_id}"
            else:
                tipo = f"Col {stim_id - 6}"

            ax.set_title(f'{tipo} (flash==2)')
            ax.set_xlabel('Muestra')
            ax.set_ylabel('Amplitud')
            ax.legend()

        plt.tight_layout()
        plt.show()

    return signal


def plot_trial_stim_segments(stimepochs, stims, labels, trial=0, modo='filas'):
    """
    Genera 6 figuras (una por estímulo) para un trial dado.
    Cada figura tiene 11 subgráficos (10 ensayos + promedio)
    del canal Cz, indicando el valor de flash (1 o 2).

    - trial: índice de trial (0..34)
    - modo: 'filas' para Row1..Row6, 'columnas' para Col1..Col6
    """
    assert 0 <= trial < 35, "trial debe estar entre 0 y 34"

    # Rango de índices (en stims/labels/epochs) correspondientes a ese trial
    start_idx = trial * repetitions
    end_idx = start_idx + repetitions

    stims_trial = stims[start_idx:end_idx]
    labels_trial = labels[start_idx:end_idx]

    # Datos epocados: (n_epochs, n_channels, n_times)
    data = stimepochs.get_data()
    n_times = data.shape[2]
    x = np.arange(n_times)

    if modo.lower() == 'filas':
        stim_ids = range(1, 7)      # Row1..Row6
        titulo_tipo = 'Filas'
    else:
        stim_ids = range(7, 13)     # Col1..Col6
        titulo_tipo = 'Columnas'

    for s in stim_ids:
        # Índices locales (0..119) dentro del trial donde el estímulo es s
        idx_local = np.where(stims_trial == s)[0]
        if len(idx_local) == 0:
            continue  # por seguridad

        # Índices globales (0..4199) dentro de stimepochs / labels
        idx_global = start_idx + idx_local

        # Extraer los 10 segmentos de ese estímulo en ese trial, canal Cz (canal 0)
        segs = data[idx_global, 0, :]          # (10, n_times)
        flash_vals = labels_trial[idx_local]   # (10,)

        # Segmento promedio
        mean_seg = np.mean(segs, axis=0)
        
        y_min =-40 #np.min(segs)
        y_max = 40 #np.max(segs)

        # Crear figura con 11 subplots (10 ensayos + promedio)
        fig, axes = plt.subplots(11, 1, figsize=(8, 14), sharex=True)
        fig.suptitle(f'Trial {trial} - {titulo_tipo} - Estímulo {s}', fontsize=14)

        # 10 ensayos
        for j in range(segs.shape[0]):
            ax = axes[j]
            flash_val = int(flash_vals[j])
            color = 'tab:red' if flash_val == 2 else 'tab:blue'
            ax.plot(x, segs[j, :], color=color,
                    label=f'Segmento {j+1} - flash={flash_val}')
            ax.legend(loc='upper right', fontsize=8)
            ax.set_ylabel('Amp.')
            ax.set_ylim(y_min, y_max)
            ax.set_xticks(x[::25])           # marcas cada 25 muestras (podés cambiarlo)
            ax.set_xticklabels(x[::25])

        # Subplot 11: promedio
        ax_mean = axes[-1]
        ax_mean.plot(x, mean_seg, color='k', linewidth=2, label='Promedio (10 ensayos)')
        ax_mean.legend(loc='upper right', fontsize=8)
        ax_mean.set_xlabel('Muestra')
        ax_mean.set_ylabel('Amp.')
        ax_mean.set_ylim(-20, 20)

        plt.tight_layout()
        plt.show()


#%%
# === First load the template.  This is the signal that will be used to DRUG the basal EEG stream.

mat = scipy.io.loadmat('data_pseudoreal/ERPTemplate.mat')
routput = mat['routput']

# In this ERPTemplate, there are two different template signals that are good.
erptemplate1 = routput[0][7][0][1][0][0][0][7] 

# The original ERPTemplate dataset has a sampling frequency of 256 so I need to perform a small downsampling to 250 Hz
erptemplate1 = np.delete( erptemplate1, range(0,256,43),0)

# FILTRADO: Reducir la plantilla ERP a un solo canal (Fz)
erptemplate1 = erptemplate1[:, ch_idx][:, np.newaxis] # New shape (250, 1)

erp_wave = erptemplate1[:, 0].reshape(-1) #ERP a incorporar en la señal

assert erp_wave.shape == (250,), f"ERP debe ser (250,), obtuve {erp_wave.shape}"



#%%
# Now load the basal EEG stream
mat = scipy.io.loadmat('data_pseudoreal/p300-subject-26.mat')

erp_size=2  #valor por el que se multiplica el ERP real
nombre_csv = r'12_RdosSpeller_PseudoReal\2_p300_subject_26\1_Sin_Alineacion\custom_epochs_ERP_0_5_BORRAR.csv'

# Data point zero for the eight channels.  Should be in V.
signal_full = mat['data'][0][0][0]  #todos los canales (n_muestras, 8)
signal = signal_full[:, ch_idx][:, np.newaxis] # Solo un canal (n_muestras, 1)

t_trials = mat['data'][0][0][3]
t_flash = mat['data'][0][0][4]
t_stim = mat['data'][0][0][2]
t_type = mat['data'][0][0][1]


#signal,erp_positions = DrugSignal_Random(signal, t_flash, jitter_max=30, return_positions=True)
signal= DrugSignal_RandomGrafico(signal,t_flash, jitter_max=30, plot_debug=True,max_plots=12)

ch_types= ['eeg'] * signal.shape[1] # ch_types es ['eeg']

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


#eeg.filter(1,20)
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



def getstims(eeg_mne, eeg_events):
    '''
    Get the stimulations.  These are the FLASHINGS of rows and columns.
    '''
    
    reject = None
    # mne.find_events busca en el canal de estímulo, que ahora es t_stim (columna del final)
    event_times = mne.find_events(eeg_events, stim_channel='t_stim',shortest_event=0, verbose=True, min_duration=0.000001, consecutive=True)
    event_id = {'Row1':1,'Row2':2,'Row3':3,'Row4':4,'Row5':5,'Row6':6,'Col1':7,'Col2':8,'Col3':9,'Col4':10,'Col5':11,'Col6':12}

    epochs = mne.Epochs(eeg_mne, event_times, event_id, tmin, tmax, proj=False,
                        baseline=None, reject=reject, preload=True,
                        verbose=True, reject_by_annotation=None)

    stims = event_times[:,-1]

    return [epochs,stims]

stimepochs, stims = getstims(eeg, eeg)


def getlabels(eeg_mne, eeg_events, event_id):
    '''
    Get the hit/no hits labels.  These are the FLASHINGS of rows and columns but selected if they are the ones that will
    trigger the P300 response or not.
    '''
    reject = None
    # mne.find_events busca en el canal de tipo, que ahora es t_type (columna del final)
    event_times = mne.find_events(eeg_events, stim_channel='t_type', shortest_event=0, verbose=True, min_duration=0.000001, consecutive=True)
    epochs = mne.Epochs(eeg_mne, event_times, event_id, tmin, tmax, proj=False,
                        baseline=None, reject=reject, preload=True,
                        verbose=True, reject_by_annotation=None)
    labels = epochs.events[:, -1]
    return [epochs, labels]

epochs, labels = getlabels(eeg, eeg, {'first':1})  #segmentos no hit
epocked = epochs.average()
epocked.plot(window_title='NoHit Averaged Signals')


epochs, labels = getlabels(eeg, eeg, {'second':2}) #segmentos hit

epocked = epochs.average()
epocked.plot(window_title='Hit Averaged Signals')

epochs, labels = getlabels(eeg, eeg, { 'first':1, 'second':2})

repetitions=120


#plot_trial_stim_segments(stimepochs, stims, labels, trial=1, modo='columnas')


# Average classification x trial (unbalanced)
# Este dataset es un dataset de calibración. El registro de EEG corresponde a un experimento del Speller
# de 35 letras (7 palabras de 5 letras).   Cada una de las letras consiste en 10 repeticiones de la intensificación 
# de los 12 estímulos distintos, siendo cada estímulo el FLASHING de una de las 6 filas o 6 columnas.
# Cada vez que se repite, se hace una permutación de los 12.
# En cada una de esos 12 estímulos, dos, uno correspondiente a una fila y a una columna, corresponden 
# a la letra que la persona está prestando atención y la idea es que el sistema descubra que letra es.

# Primero tengo que agarrar la lista de labels y asignar a los 420 (35x12)
# el label que le corresponde a cada uno.  Es decir de los primeros 12, 10
# son no hits y 2 hits.

# hlbls tiene pares (r,c) que representan la fila y la columna donde está la letra
# que la persona tiene que elegir. 
hlbls = []
hpreds = []
classlabels=np.asarray([])
for trial in range(0,35):
   
    a=np.zeros((12*10,2))  # guarda los datos de una ronda: para cada letra tengo 120 estímulos (12 fila/column por 10 veces que se hace el experimento)
    a[:,0] = stims[0+120*trial:0+120*trial+120]  # extrae el valor del stim de 1 a 12
    a[:,1] = labels[0+120*trial:0+120*trial+120]  # extrae el valor del flash 1 o 2

    b=np.zeros((12,1))  

    for i in range(1,13):
        b[i-1] = np.unique(a[a[:,0]==i,1])

    for i in range(0,6):  #busca en las 6 filas el segmento con etiqueta 2 (Hit)
        if (b[i]==2):
            r = i+1      #fila con estímulo positivo

    for i in range(6,12): #busca en las 6 columnas el segmento con etiqueta 2(Hit)
        if (b[i]==2):
            c = i+1       #columna con estímulo positivo

    classlabels = np.append( classlabels, b )

    assert (r!=0 and c!=0), 'Error %d,%d' % (r,c) 
    hlbls.append( (r,c) )  #almacena las coordenadas de la letra seleccionada


def SpellMeLetter(row, col):
    spellermatrix = [ ['A','B','C','D','E','F'],
                      [ 'G','H','I','J','K','L'],
                 [ 'M','N','O','P','Q','R'],
                 [ 'S','T','U','V','W','X'],
                 [ 'Y','Z','1','2','3','4'],
                 [ '5','6','7','8','9','_'] ]

    return spellermatrix[row-1][col-1-6]

# Esta es la frase de 7 palabras de 5 letras que la persona tiene que producir.
for i in range(0,35):
    print(SpellMeLetter(hlbls[i][0],hlbls[i][1]),end='')

print()


# Luego necesito calcular los 420 averaging (de repetitions)
# Finalmente aprendo con 180 y me fijo si predigo los 240
# De los 240 adivino 20 letras (de a pares) y con eso calculo la performance

def getaverageepoch(singleepoch):
    '''
    Build the epochs based on each stimulation (1-12), and put all the epochs togheter.
    '''
    # epochs_data se inicializa correctamente dentro del bucle de trial=0
    epochs_data = None 
    
    for trial in range(0,35):
        # Asegurarse de que el slicing sea seguro
        start_idx = repetitions * trial
        end_idx = start_idx + repetitions
        epochstrial = singleepoch[start_idx:end_idx]

        epochr1 = epochstrial['Row1']
        epochr2 = epochstrial['Row2']
        epochr3 = epochstrial['Row3']
        epochr4 = epochstrial['Row4']
        epochr5 = epochstrial['Row5']
        epochr6 = epochstrial['Row6']

        epochc1 = epochstrial['Col1']
        epochc2 = epochstrial['Col2']
        epochc3 = epochstrial['Col3']
        epochc4 = epochstrial['Col4']
        epochc5 = epochstrial['Col5']
        epochc6 = epochstrial['Col6']

        epoch_averages = [
            epochr1.average().data, epochr2.average().data, epochr3.average().data, 
            epochr4.average().data, epochr5.average().data, epochr6.average().data,
            epochc1.average().data, epochc2.average().data, epochc3.average().data, 
            epochc4.average().data, epochc5.average().data, epochc6.average().data
        ]
        
        if (trial==0):
            # Inicializar con los 12 promedios del primer trial
            epochs_data = np.array(epoch_averages)
        else:
            # Concatenar los 12 promedios de los trials subsecuentes
            epochs_data = np.concatenate((epochs_data, np.array(epoch_averages)), axis=0)

    # There are 420 epochs, which correspond to 35 letters, in groups of 12.
    events=np.array([np.arange(420),np.zeros(420), classlabels])
    events = events.T
    events = events.astype(int)

    #tmin = 0
    event_id = { 'first':1, 'second':2 }
    
    info = mne.create_info(ch_names, FRECUENCIA_MUESTREO, ch_types=ch_types) 
    custom_epochs = mne.EpochsArray(epochs_data, info, events, tmin, event_id) 

    return custom_epochs

# avepochs contains all the 420 averaged epochs, 7 letters of 5, with 12 each.
custom_epochs = getaverageepoch(stimepochs)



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


# SVM NO LINEAL: kernel RBF - Función

clf = SVC(
    kernel='rbf',
    probability=True,
    C=1.0,
    gamma='scale',
    class_weight='balanced', 
    random_state=0
)

imputer = SimpleImputer(missing_values=np.nan, strategy='constant', fill_value=0)

training = range(0, 180)
test = range(180, 420)

eeg_data = custom_epochs.get_data()
eeg_data = eeg_data.reshape(eeg_data.shape[0], -1)
eeg_data = eeg_data[:, 0:201]

# Imputación (igual que antes)
X = imputer.fit_transform(eeg_data)

# ENTRENAR
clf.fit(X[training], classlabels[training])

# Probabilidades para test
#probs_test = clf.predict_proba(X[test])   # shape: (n_test, 2)
print("Clases del modelo SVM:", clf.classes_)  # debería mostrar [1 2]
scores_test = clf.decision_function(X[test]) 


# Armamos matriz completa de probabilidades como antes
classpreds = np.zeros(420) 
classpreds[test] = scores_test 

hpreds = []

for trial in range(15,35):
    # --- FILA (rows) ---
    r = np.argmax(classpreds[trial*12+0 : trial*12+6]) + 1

    # --- COLUMNA (columns) ---
    c = np.argmax(classpreds[trial*12+6 : trial*12+12]) + 1

    hpreds.append((r,c))


 
for i in range(15,35):
    print(SpellMeLetter(hpreds[i-15][0],hpreds[i-15][1]),end='')
print()


target_names = ['nohit', 'hit']
report = classification_report(classlabels[test], clf.predict(X[test]), target_names=target_names)
print(report)
cm = confusion_matrix(classlabels[test], clf.predict(X[test]) )
print (cm)
cm_normalized = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
acc=(cm[0,0]+cm[1,1])*1.0/(np.sum(cm))
# %%











