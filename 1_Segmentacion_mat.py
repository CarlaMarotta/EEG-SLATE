'''
OBJETIVO: segmentar la señal sin ERP para luego ver el histograma.
Se debe comentar el código de filtrado si no se quiere aplicar el filtro

'''

# LIBRERÍAS
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
import os
import scipy.io
from scipy.stats import gamma as gamma_dist
from scipy.signal import butter, filtfilt
from scipy.signal import iirnotch
from scipy.signal import butter, filtfilt, iirnotch

#FUNCIONES
# %%
def load_mat_signal(file_path, channel_name='CZ'):
    """
    Carga un archivo .mat con señal EEG y extrae un canal específico.
    """
    mat_data = scipy.io.loadmat(file_path)
    fs = int(mat_data['Fs'].item())
    channel_names = [str(ch[0]) for ch in mat_data['channelNames'][0]]
    ch_index = channel_names.index(channel_name)
    signal = mat_data['samples'][:, ch_index]
    return signal, fs




def segmento(signal, fs, segment_duration_s=2):
   
    segment_samples = segment_duration_s * fs
    total_samples = len(signal)
    num_segments = total_samples // segment_samples
    segments = np.zeros((num_segments, segment_samples))
   

    for i in range(num_segments):
        start_idx = i * segment_samples
        segment = np.zeros(segment_samples)
        segments[i] = segment + signal[start_idx:start_idx + segment_samples]

    return segments


def aplicar_filtros(segmentos, fs=250):
    # Filtro notch 60 Hz
    b_notch, a_notch = iirnotch(w0=60, Q=30, fs=fs)
    segmentos = np.array([filtfilt(b_notch, a_notch, seg) for seg in segmentos])

    # Filtro notch 120 Hz
    b_notch2, a_notch2 = iirnotch(w0=120, Q=30, fs=fs)
    segmentos = np.array([filtfilt(b_notch2, a_notch2, seg) for seg in segmentos])

    # Filtro pasabajo 30 Hz
    b_low, a_low = butter(4, 30 / (fs / 2), btype='low')
    segmentos_filtrados = np.array([filtfilt(b_low, a_low, seg) for seg in segmentos])

    return segmentos_filtrados


# SEGMENTACIÓN
# %%

file_path = 'data/p300S08.mat'
signal, fs = load_mat_signal(file_path, channel_name='CZ')
segments = segmento(signal, fs, segment_duration_s=2)
#segments_filt=aplicar_filtros(segments,fs=250)


# %%
# Se guarda cada segmento en un archivo CSV
for i, segment in enumerate(segments):
    pd.DataFrame(segment).to_csv(f'Rdos_Segmentos/segmento_test_08/segment_{i+1}.csv', index=False, header=False)


