'''
FUNCIONES GENERALES PARA USO EN DIFERENTES SCRIPTS
'''

#%%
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
from scipy.stats import norm
from scipy.stats import gamma
from scipy.special import digamma, polygamma, gammaln
from scipy.stats import laplace
from scipy.stats import t
from scipy.optimize import minimize

#%%
# Levanta la información de un archivo .mat
def load_mat_signal(file_path, channel_name):
    """
    Carga un archivo .mat con señal EEG y extrae un canal específico.
    """
    mat_data = scipy.io.loadmat(file_path)
    fs = int(mat_data['Fs'].item())
    channel_names = [str(ch[0]) for ch in mat_data['channelNames'][0]]
    ch_index = channel_names.index(channel_name)
    signal = mat_data['samples'][:, ch_index]
    return signal, fs

# Levanta la información de un archivo .edf
def load_edf_signal(file_path):
    """
    Carga un archivo .edf con señal EEG y extrae un canal específico.
    """
    edf_data = mne.io.read_raw_edf(file_path, preload=True)
    fs = edf_data.info['sfreq']  # frecuencia de muestreo
    signal_data_volts = edf_data.get_data()
    signal_data_microvolts = signal_data_volts * 1e6 
    signal = signal_data_microvolts[0, :]     # por ejemplo, canal 0 o canal 1
    
    return signal, fs

# Crea un ERP artificial  => Queda ******************************
def create_erp(fs, n200_amp, p300_amp,n200_time,p300_time,n200_width,p300_width):
    """
    Crea un ERP simulado compuesto por un N200 y un P300.
    n200_amp y p300_amp => amplitud de la onda
    n200_time y p300_time => momento del tiempo en el que se verifica el pico de la onda (mu)
    n200_width y p300_width => ancho de la onda (desvío estandar)
    """
    t = np.linspace(0, 1, fs)  #se dibuja en un segundo de tiempo
    n200 = n200_amp * np.exp(-((t - n200_time) ** 2) / (2 * (n200_width ** 2)))
    p300 = p300_amp * np.exp(-((t - p300_time) ** 2) / (2 * (p300_width ** 2)))
    
    return n200 + p300  #IMPORTANTE => suma los valores => el mínimo de n200 no es el del parámetro

# Inserta el ERP en forma centrada en una señal existente
def insert_erp_into_signal(signal, fs, erp_model, segment_duration_s):
    """
    Inserta el ERP en el centro de cada segmento de la señal original.
    """
    segment_samples = segment_duration_s * fs
    total_samples = len(signal)
    num_segments = total_samples // segment_samples
    insert_start = (segment_samples - len(erp_model)) // 2
    segments = np.zeros((num_segments, segment_samples))
    print(f"Muestras del segmento: {segment_samples}")
    print(f"Muestras totales: {total_samples}")
    print(f"Largo del ERP: {len(erp_model)}")
    print(f"Inicio del ERP: {insert_start}")
  
    for i in range(num_segments):
        start_idx = i * segment_samples
        segment = np.zeros(segment_samples)
        segment[insert_start:insert_start + len(erp_model)] = erp_model
        segments[i] = segment + signal[start_idx:start_idx + segment_samples]

    return segments


# Inserta el ERP en una señal existente en forma aleatoria dentro del segundo y tercer cuarto de la señal
def insert_erp_into_signal_random(signal, fs, erp_model, segment_duration_s):
    """
    Inserta el ERP en una ubicación aleatoria dentro del segundo o tercer cuarto de cada segmento.
    """
    segment_samples = int(segment_duration_s * fs)
    total_samples = len(signal)
    num_segments = total_samples // segment_samples
    
    # Calcular el rango de inserción
    # Segundo cuarto: desde el 25% hasta el 50% del segmento
    # Tercer cuarto: desde el 50% hasta el 75% del segmento
    
    # Rango de inicio para el ERP
    start_of_second_quarter = int(segment_samples * 0.25)
    end_of_third_quarter = int(segment_samples * 0.75)
    
    # Asegurarse de que el ERP no se extienda fuera del segmento
    max_insert_start = end_of_third_quarter - len(erp_model)
    
    # Asegurarse de que haya espacio para el ERP
    if max_insert_start <= start_of_second_quarter:
        raise ValueError("El ERP es demasiado largo para el rango de inserción especificado.")
    
    segments = np.zeros((num_segments, segment_samples))

    for i in range(num_segments):
        start_idx = i * segment_samples
        
        # Calcular un inicio aleatorio para el ERP dentro del rango
        random_insert_start = np.random.randint(start_of_second_quarter, max_insert_start)
        
        segment = np.zeros(segment_samples)
        segment[random_insert_start:random_insert_start + len(erp_model)] = erp_model
        segments[i] = segment + signal[start_idx:start_idx + segment_samples]

    return segments

# Realiza el promedio de segmentos
def compute_average_erp(segments):
    """
    Calcula el promedio de los segmentos.
    """
    return segments.mean(axis=0)


def plot_average_erp(avg_erp, fs, segment_duration_s=2):
    """
    Grafica el ERP promedio.
    """
    t = np.linspace(0, segment_duration_s, segment_duration_s * fs)
    plt.figure(figsize=(10, 4))
    plt.plot(t, avg_erp, label="ERP promedio")
    plt.axvline(segment_duration_s / 2, color='gray', linestyle='--', label="Centro del ERP")
    plt.title("ERP promedio tras inserción")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (µV)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
# Aplica filtros a un conjunto de segmentos
def aplicar_filtros(segmentos, fs):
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


#Aplicar filtros a un único segmento
def aplicar_filtros_a_segmento(segmento, fs):
    """
    Aplica una serie de filtros a un solo segmento de señal, incluyendo
    filtros notch, un filtro pasabajos y un filtro de media móvil.

    Args:
        segmento (np.array): El segmento de señal a filtrar.
        fs (int): Frecuencia de muestreo de la señal en Hz.

    Returns:
        np.array: El segmento filtrado.
    """
    # 1. Filtro notch 60 Hz
    b_notch, a_notch = iirnotch(w0=60, Q=30, fs=fs)
    segmento_filtrado = filtfilt(b_notch, a_notch, segmento)

    # 2. Filtro notch 120 Hz
    b_notch2, a_notch2 = iirnotch(w0=120, Q=30, fs=fs)
    segmento_filtrado = filtfilt(b_notch2, a_notch2, segmento_filtrado)

    # 3. Filtro pasabajo 30 Hz
    b_low, a_low = butter(4, 30 / (fs / 2), btype='low')
    segmento_filtrado = filtfilt(b_low, a_low, segmento_filtrado)
    
    
    return segmento_filtrado


#Recorta la señal a fin de eliminar artefactos de mucha amplitud
def recortar_amplitud(senal, umbral=20):
    """
    Recorta la amplitud de una señal para que se mantenga dentro del rango [-umbral, +umbral].

    Args:
        senal (np.array): La señal a recortar.
        umbral (float): El valor máximo absoluto permitido.

    Returns:
        np.array: La señal con los valores de amplitud recortados.
    """
    # np.clip es la función de NumPy ideal para esta tarea.
    # Recorta todos los valores en el array para que estén dentro del rango especificado.
    senal_recortada = np.clip(senal, a_min=-umbral, a_max=umbral)
    return senal_recortada


# Segmenta un señal
def segmento(signal, fs, segment_duration_s):
   
    segment_samples = segment_duration_s * fs
    total_samples = len(signal)
    num_segments = total_samples // segment_samples
    segments = np.zeros((num_segments, segment_samples))
   

    for i in range(num_segments):
        start_idx = i * segment_samples
        segment = np.zeros(segment_samples)
        segments[i] = segment + signal[start_idx:start_idx + segment_samples]

    return segments

# Crea una señal 100% artificial a partir de la distribución normal  => queda*********
def generate_signal(fs, duration, mu1, mu2, sigma, n_partes):
    """
    Genera una señal de duración 'duration' segundos con frecuencia de muestreo fs.
    - Primera parte: distribución normal N(mu1, sigma^2)
    - Segunda parte: distribución normal N(mu2, sigma^2)
    """
    n_samples = int(fs * duration)
    half = n_samples // n_partes
    # Generación de ambas mitades
    sig1 = np.random.normal(loc=mu1, scale=sigma, size=half)
    sig2 = np.random.normal(loc=mu2, scale=sigma, size=n_samples - half)
    signal = np.concatenate((sig1, sig2))
    # Vector de tiempo
    time = np.arange(n_samples) / fs
    return time, signal


#Elimina los outliers de un segmento usando el rango intercuartílico (IQR)
def eliminar_outliers(segmento):
        
    Q1 = np.percentile(segmento, 25)  # Primer cuartil
    Q3 = np.percentile(segmento, 75)  # Tercer cuartil
    IQR = Q3 - Q1  # Rango intercuartílico
    
    # Definir los límites para los outliers
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    
    # Filtrar los valores que están dentro del rango permitido
    #segmento_sin_outliers = [z for z in segmento if limite_inferior <= z <= limite_superior]
    segmento[segmento < limite_inferior] = limite_inferior
    segmento[segmento > limite_superior] = limite_superior
    
    return np.array(segmento)

#Estandariza el segmento para que los valores estén entre 0 y 1
def estandarizar_segmento(segmento):
       
    min_val = np.min(segmento)
    max_val = np.max(segmento)
    return (segmento - min_val) / (max_val - min_val)  # Escala entre 0 y 1

#Transforma los datos de forma que todos sean no negativos
def transformar_datos(segmento):
               
    # Encontramos el valor mínimo de los datos
    min_z = np.min(segmento)
    
    # Sumamos una constante para que todos los valores sean no negativos
    epsilon = 1e-5  # Evitar valores exactamente cero
    segmento_transformado = segmento - min_z + epsilon
    
    return segmento_transformado


#Generar una señal que solo contenga un erp personalizado =>Queda******
def generar_segmento_con_erp_personalizado(
    duracion_segmento,
    frecuencia_muestreo,
    inicio_erp_segundos,
    ruido_std,
    # Parámetros para tu función create_erp
    erp_n200_amp,
    erp_p300_amp,
    erp_n200_time,
    erp_p300_time,
    erp_n200_width,
    erp_p300_width
):
    """
    Genera un segmento de tiempo de duración específica con un ERP artificial
    (creado con tu función create_erp) insertado en una posición determinada.

    Args:
        duracion_segmento (float): Duración total del segmento en segundos (e.g., 2 segundos).
        frecuencia_muestreo (int): Frecuencia de muestreo en Hz (e.g., 250 Hz).
        inicio_erp_segundos (float): Tiempo en segundos donde comienza el ERP dentro del segmento.
                                     Debe ser >= 0 y < duracion_segmento.
        ruido_std (float): Desviación estándar del ruido gaussiano añadido al segmento.
        # Parámetros de tu función create_erp
        erp_n200_amp (float): Amplitud del N200.
        erp_p300_amp (float): Amplitud del P300.
        erp_n200_time (float): Momento del pico N200 dentro del ERP base (0-1s).
        erp_p300_time (float): Momento del pico P300 dentro del ERP base (0-1s).
        erp_n200_width (float): Ancho del N200.
        erp_p300_width (float): Ancho del P300.

    Returns:
        tuple: Un array de numpy con el segmento de datos y un array de tiempo correspondiente.
    """
    puntos_segmento = int(duracion_segmento * frecuencia_muestreo)
    tiempo_segmento = np.linspace(0, duracion_segmento, puntos_segmento, endpoint=False)
    num_muestras = np.arange(puntos_segmento) # <-- Nuevo: array de índices de muestra

    # Inicializar el segmento con ruido
    #segmento_datos = np.random.normal(0, ruido_std, puntos_segmento)

    # Inicializar el segmento sin ruido
    segmento_datos=np.zeros(puntos_segmento)


    # Generar el ERP artificial usando tu función
    erp_generado = create_erp(
        fs=frecuencia_muestreo, # Importante: usar la frecuencia de muestreo del segmento
        n200_amp=erp_n200_amp,
        p300_amp=erp_p300_amp,
        n200_time=erp_n200_time,
        p300_time=erp_p300_time,
        n200_width=erp_n200_width,
        p300_width=erp_p300_width
    )
    
      
    
    # Calcular el índice de inicio del ERP dentro del segmento
    idx_inicio_erp = int(inicio_erp_segundos * frecuencia_muestreo)

    # Calcular el índice de fin del ERP para no salirse del segmento
    idx_fin_erp = idx_inicio_erp + len(erp_generado)

    # Asegurarse de que el ERP no se extienda más allá del final del segmento
    if idx_fin_erp > puntos_segmento:
        # Si el ERP es más largo de lo que queda del segmento, lo recortamos
        erp_a_insertar = erp_generado[:puntos_segmento - idx_inicio_erp]
        idx_fin_erp = puntos_segmento
    else:
        erp_a_insertar = erp_generado

    # Insertar el ERP en el segmento
    if idx_inicio_erp < puntos_segmento: # Asegurarse de que el inicio esté dentro del segmento
        segmento_datos[idx_inicio_erp:idx_fin_erp] += erp_a_insertar

    return segmento_datos, tiempo_segmento, num_muestras

#Generar un señal que tenga valores aleatorios con Distribución Normal. Se puede partir la señal en dos
def generate_signal(fs=250, duration=2.0, mu1=0.0, mu2=5.0, sigma=1.0, n_partes=2):
    """
    Genera una señal de duración 'duration' segundos con frecuencia de muestreo fs.
    - Primera parte: distribución normal N(mu1, sigma^2)
    - Segunda parte: distribución normal N(mu2, sigma^2)
    """
    n_samples = int(fs * duration)
    half = n_samples // n_partes
    # Generación de ambas mitades
    sig1 = np.random.normal(loc=mu1, scale=sigma, size=half)
    sig2 = np.random.normal(loc=mu2, scale=sigma, size=n_samples - half)
    signal = np.concatenate((sig1, sig2))
    # Vector de tiempo
    time = np.arange(n_samples) / fs
    return time, signal


#Creación de un ERP - esta nueva función genera una función del largo del erp. No como la anterior que 
#insertaba el ERP en una señal de un segundo.

def create_erp1(fs, n200_amp, p300_amp, n200_time, p300_time, n200_width, p300_width):
    
    """
    Crea un ERP simulado compuesto por un N200 y un P300,
    donde la duración es determinada por el ancho y la posición de los picos.

    Args:
        fs (int): Frecuencia de muestreo.
        n200_amp (float): Amplitud del N200.
        p300_amp (float): Amplitud del P300.
        n200_time (float): Momento del pico N200 (o valor medio de la gaussiana).
        p300_time (float): Momento del pico P300 (o valor medio de la gaussiana).
        n200_width (float): Ancho de la onda N200 (desviación estándar).
        p300_width (float): Ancho de la onda P300 (desviación estándar).

    Returns:
        np.ndarray: Array de numpy con el ERP generado.
    """
    # Se calcula la duración del ERP para asegurar que se capture toda la forma de onda.
    # Usamos 5 desviaciones estándar para incluir la mayor parte de la energía de la onda.
    duracion_pico_n200 = n200_time + 5 * n200_width
    duracion_pico_p300 = p300_time + 5 * p300_width
    
    # La duración final es la más larga de las dos componentes
    erp_duration_calculada = max(duracion_pico_n200, duracion_pico_p300)
    
    # Asegurarse de que la duración sea al menos la del último pico.
    # Por si las anchuras son muy pequeñas
    erp_duration = max(erp_duration_calculada, p300_time + 0.1) # Agregamos un pequeño margen
    
    # Se genera el vector de tiempo en función de la duración calculada
    t = np.linspace(0, erp_duration, int(fs * erp_duration))
    
    n200 = n200_amp * np.exp(-((t - n200_time) ** 2) / (2 * (n200_width ** 2)))
    p300 = p300_amp * np.exp(-((t - p300_time) ** 2) / (2 * (p300_width ** 2)))
    
    return n200 + p300

#Otra versión cambiando la fórmula de duracion_pico y la duracion del ERP
def create_erp2(fs, n200_amp, p300_amp, n200_time, p300_time, n200_width, p300_width):
    
    """
    Crea un ERP simulado compuesto por un N200 y un P300,
    donde la duración es determinada por el ancho y la posición de los picos.

    Args:
        fs (int): Frecuencia de muestreo.
        n200_amp (float): Amplitud del N200.
        p300_amp (float): Amplitud del P300.
        n200_time (float): Momento del pico N200 (o valor medio de la gaussiana).
        p300_time (float): Momento del pico P300 (o valor medio de la gaussiana).
        n200_width (float): Ancho de la onda N200 (desviación estándar).
        p300_width (float): Ancho de la onda P300 (desviación estándar).

    Returns:
        np.ndarray: Array de numpy con el ERP generado.
    """
    # Se calcula la duración del ERP para asegurar que se capture toda la forma de onda.
    duracion_pico_n200 =   2*n200_time
    duracion_pico_p300 =   p300_time
    
    # La duración final es la más larga de las dos componentes
    #erp_duration_calculada = max(duracion_pico_n200, duracion_pico_p300)
    erp_duration = duracion_pico_n200+ duracion_pico_p300
    
    # Se genera el vector de tiempo en función de la duración calculada
    t = np.linspace(0, erp_duration, int(fs * erp_duration))
    
    n200 = n200_amp * np.exp(-((t - n200_time) ** 2) / (2 * (n200_width ** 2)))
    p300 = p300_amp * np.exp(-((t - p300_time) ** 2) / (2 * (p300_width ** 2)))
    
    return n200 + p300


#*******************************************************************
# DISTRIBUCIÓN NORMAL
#*******************************************************************


# Encontrar el punto de máxima verosimilitud sin ventanas optimizado
def encontrar_punto_cambio_verosimilitud_normal_fast(segmento, min_size=10, eps_var=1e-12, graficar=False):
    x = np.asarray(segmento, dtype=float)
    n = x.size
    print(f"Total Muestras: {n}")

    if n < 2 * min_size + 1:
        return None

    # Prefijos: S[k]=sum x[:k], Q[k]=sum x[:k]^2
    S = np.zeros(n + 1, dtype=float)
    Q = np.zeros(n + 1, dtype=float)
    S[1:] = np.cumsum(x)
    Q[1:] = np.cumsum(x * x)

    puntos = np.arange(min_size, n - min_size)

    # L1 para cada t
    n1 = puntos.astype(float)
    sum1 = S[puntos]
    sumsq1 = Q[puntos]
    mu1 = sum1 / n1
    var1 = (sumsq1 / n1) - mu1 * mu1
    var1 = np.maximum(var1, eps_var)  # evita var<=0

    # L2 para cada t
    n2 = (n - puntos).astype(float)
    sum2 = S[n] - S[puntos]
    sumsq2 = Q[n] - Q[puntos]
    mu2 = sum2 / n2
    var2 = (sumsq2 / n2) - mu2 * mu2
    var2 = np.maximum(var2, eps_var)

    # logL total usando MLE (forma cerrada)
    # logL = -n/2 * (log(2π var) + 1)
    logL1 = -0.5 * n1 * (np.log(2.0 * np.pi * var1) + 1.0)
    logL2 = -0.5 * n2 * (np.log(2.0 * np.pi * var2) + 1.0)
    logL_total = logL1 + logL2

    idx_best = int(np.argmax(logL_total))
    mejor_punto = int(puntos[idx_best])
    mejor_logL = float(logL_total[idx_best])

    if graficar:
        plt.figure(figsize=(12, 6))
        plt.plot(puntos, logL_total, label='Log-Verosimilitud Total')
        plt.axvline(x=mejor_punto, linestyle='--', label=f'Punto Óptimo ({mejor_punto})')
        plt.title('Curva de Log-Verosimilitud vs Punto de Cambio - Distribución Normal')
        plt.xlabel('Índice del Punto de Cambio')
        plt.ylabel('Log-Verosimilitud Total')
        plt.legend()
        plt.show()

    print(f"Mayor Log Verosimilitud: {mejor_logL}")
    print(f"Punto de transición: {mejor_punto}")
    return mejor_punto


# Encontrar el par de puntos de máxima verosimilitud sin ventanas optimizado
def encontrar_dos_puntos_cambio_verosimilitud_normal_fast(segmento, paso, eps_var=1e-12, graficar=False):
    """
    Encuentra dos puntos de cambio (j y m) maximizando la log-verosimilitud total
    de 3 tramos Normal (parte1, parte2, parte3), usando forma cerrada + prefijos.
    NO usa norm.fit ni norm.pdf.
    Mantiene la matriz log_verosimilitudes de tamaño (n_total, n_total).
    """
    x = np.asarray(segmento, dtype=float)
    n_total = len(x)
    print(f"Total de muestras: {n_total}")
    print(f"Búsqueda con un paso de: {paso}")

    mejor_log_verosimilitud = -np.inf
    mejor_punto_j = None
    mejor_punto_m = None

    # Prefijos: S[k]=sum x[:k], Q[k]=sum x[:k]^2
    S = np.zeros(n_total + 1, dtype=float)
    Q = np.zeros(n_total + 1, dtype=float)
    S[1:] = np.cumsum(x)
    Q[1:] = np.cumsum(x * x)

    # Log-verosimilitud Normal evaluada en el MLE para el tramo [a,b)
    def logL_tramo(a, b):
        n = b - a
        if n <= 1:
            return -np.inf
        s = S[b] - S[a]
        ss = Q[b] - Q[a]
        mu = s / n
        var = (ss / n) - mu * mu
        var = max(var, eps_var)
        # logL = -n/2 * (log(2π var) + 1)  (en el MLE)
        return -0.5 * n * (np.log(2.0 * np.pi * var) + 1.0)

    # Rango de búsqueda para j, con paso
    rango_j = range(10, n_total - 20, paso)

    # Mantener matriz completa (como tu versión)
    log_verosimilitudes = np.full((n_total, n_total), np.nan, dtype=float)

    for j in rango_j:
        rango_m = range(j + 10, n_total - 10, paso)
        for m in rango_m:
            # Tramos: [0,j), [j,m), [m,n)
            if j > 1 and (m - j) > 1 and (n_total - m) > 1:
                log_vero1 = logL_tramo(0, j)
                log_vero2 = logL_tramo(j, m)
                log_vero3 = logL_tramo(m, n_total)

                log_total = log_vero1 + log_vero2 + log_vero3
                log_verosimilitudes[j, m] = log_total

                if log_total > mejor_log_verosimilitud:
                    mejor_log_verosimilitud = log_total
                    mejor_punto_j = j
                    mejor_punto_m = m

    # --- Visualización de los resultados (igual que antes) ---
    '''
    if graficar:
        plt.figure(figsize=(12, 6))
        plt.imshow(
            log_verosimilitudes.T,
            origin='lower',
            extent=[0, n_total, 0, n_total],
            aspect='auto',
            cmap='viridis'
        )
        plt.colorbar(label='Log-Verosimilitud Total')

        if mejor_punto_j is not None and mejor_punto_m is not None:
            plt.scatter(
                mejor_punto_j, mejor_punto_m,
                color='red', s=100,
                label=f'Puntos Óptimos: ({mejor_punto_j}, {mejor_punto_m})'
            )
            plt.title('Mapa de Calor de Log-Verosimilitud para dos puntos de cambio')
            plt.legend()

        plt.xlabel('Índice del primer punto de cambio (j)')
        plt.ylabel('Índice del segundo punto de cambio (m)')
        plt.show()
'''
    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Puntos de transición: j={mejor_punto_j}, m={mejor_punto_m}")

    return mejor_punto_j, mejor_punto_m

# Maximización de la función de verosimilitud distribución normal con dos puntos, refinado
def encontrar_puntos_cambio_optimizada_por_refinamiento(segmento, paso_inicial, intervalo_muestras):
    """
    Encuentra dos puntos de cambio en dos fases: una búsqueda gruesa inicial
    y una búsqueda fina en un intervalo reducido.

    Args:
        segmento (np.ndarray): Array con los datos de la señal a analizar.
        paso_inicial (int): El paso (step) para la búsqueda inicial gruesa.
        intervalo_muestras (int): El número de muestras a cada lado de los
                                   puntos de cambio para la búsqueda fina.

    Returns:
        tuple: Tupla con los índices de los dos puntos de cambio óptimos (j, m).
    """
    n_total = len(segmento)
    print("--- FASE 1: BÚSQUEDA GRUESA ---")
    
    # 1. Búsqueda Gruesa (con un paso grande) para obtener puntos de cambio aproximados
    #j_aprox, m_aprox = encontrar_dos_puntos_cambio_verosimilitud_normal(segmento, paso=paso_inicial)
    j_aprox, m_aprox = encontrar_dos_puntos_cambio_verosimilitud_normal_fast(segmento, paso=paso_inicial, eps_var=1e-12, graficar=False)

    if j_aprox is None or m_aprox is None:
        print("No se encontraron puntos de cambio en la fase de búsqueda gruesa.")
        return None, None
    
    print(f"\n--- FASE 2: REFINAMIENTO ---")
    print(f"Puntos aproximados: j={j_aprox}, m={m_aprox}")

    # 2. Definir el intervalo para la búsqueda fina
    # Calcular el inicio y el final del segmento de interés
    inicio_refinamiento = max(0, j_aprox - intervalo_muestras)
    fin_refinamiento = min(n_total, m_aprox + intervalo_muestras)
    
    # Extraer el sub-segmento para la búsqueda fina
    segmento_refinado = segmento[inicio_refinamiento:fin_refinamiento]

    # Ajustar los puntos de cambio dentro del segmento refinado
    # El primer punto de cambio se buscará a partir de inicio_refinamiento + 10
    # El segundo punto de cambio se buscará a partir del primer punto de cambio + 10
   # j_search_range = range(10, (m_aprox - inicio_refinamiento) + intervalo_muestras - 10)
   # m_search_range = range(20, (fin_refinamiento - inicio_refinamiento) - 10)

    # 3. Búsqueda Fina (con paso = 1) en el segmento refinado
    #j_fino, m_fino = encontrar_dos_puntos_cambio_verosimilitud_normal(segmento_refinado,paso=1)
    j_fino, m_fino = encontrar_dos_puntos_cambio_verosimilitud_normal_fast(segmento_refinado, paso=1, eps_var=1e-12, graficar=True)
       
    
    # Ajustar los resultados a la posición original del segmento
    j_optimo = inicio_refinamiento + j_fino
    m_optimo = inicio_refinamiento + m_fino
    
    print(f"\nPuntos de cambio finales: j={j_optimo}, m={m_optimo}")
    return j_optimo, m_optimo



#*******************************************************************
# DISTRIBUCIÓN GAMMA
#*******************************************************************

# Versión optimizada
def encontrar_punto_cambio_verosimilitud_gamma_fast(
    segmento,
    min_size=10,
    eps=1e-12,
    max_iter=30,
    tol=1e-8,
    graficar=False
):
    """
    Punto de cambio para Gamma (loc=0) maximizando log-verosimilitud total.
    Acelera evitando gamma.fit y evitando gamma.pdf en loops.

    - Usa prefijos de sum(x) y sum(log x)
    - Estima alpha por Newton-Raphson resolviendo:
        log(alpha) - digamma(alpha) = log(mean(x)) - mean(log(x))
      y luego theta = mean(x)/alpha
    - Calcula logL en forma cerrada:
        logL = (alpha-1)*sumlog - sumx/theta - n*(gammaln(alpha) + alpha*log(theta))
    """
    x = np.asarray(segmento, dtype=float)
    n = x.size
    print(f"Total Muestras: {n}")

    if n < 2 * min_size + 1:
        return None

    # --- Chequeo Gamma: requiere x > 0 (con loc=0) ---
    if np.any(x <= 0):
        raise ValueError(
            "Gamma con loc=0 requiere que todos los valores sean > 0. "
            "Tu segmento tiene valores <= 0. "
            "Soluciones típicas: aplicar shift (x - min(x) + c), o usar otra magnitud (p.ej. |x|, potencia), "
            "o estimar loc también (más lento)."
        )

    # Prefijos: sum(x) y sum(log x)
    Sx = np.zeros(n + 1, dtype=float)
    Sl = np.zeros(n + 1, dtype=float)
    Sx[1:] = np.cumsum(x)
    Sl[1:] = np.cumsum(np.log(x))

    puntos = np.arange(min_size, n - min_size)

    # --- Inicialización rápida para alpha (Minka) ---
    # alpha0 ≈ (3 - A + sqrt((A-3)^2 + 24A)) / (12A), con A = log(mean) - mean(log)
    def alpha_init(mean, meanlog):
        A = np.log(mean) - meanlog
        A = max(A, eps)
        return (3 - A + np.sqrt((A - 3)**2 + 24*A)) / (12*A)

    # --- Newton-Raphson para alpha ---
    def alpha_mle(nw, sumx, sumlog):
        mean = sumx / nw
        meanlog = sumlog / nw
        A = np.log(mean) - meanlog  # RHS
        A = max(A, eps)

        a = alpha_init(mean, meanlog)
        a = max(a, eps)

        for _ in range(max_iter):
            # f(a) = log(a) - digamma(a) - A = 0
            f = np.log(a) - digamma(a) - A
            # f'(a) = 1/a - polygamma(1,a)
            fp = (1.0 / a) - polygamma(1, a)

            step = f / fp
            a_new = a - step

            # seguridad numérica
            if not np.isfinite(a_new) or a_new <= 0:
                a_new = max(a * 0.5, eps)

            if abs(a_new - a) < tol * a:
                a = a_new
                break
            a = a_new

        return max(a, eps)

    def logL_gamma(nw, sumx, sumlog, alpha):
        # theta MLE con loc=0: theta = mean/alpha
        mean = sumx / nw
        theta = mean / alpha
        theta = max(theta, eps)

        # logL = (alpha-1)*sumlog - sumx/theta - nw*(gammaln(alpha) + alpha*log(theta))
        return (alpha - 1.0) * sumlog - (sumx / theta) - nw * (gammaln(alpha) + alpha * np.log(theta))

    logL_total = np.empty(puntos.size, dtype=float)

    mejor = -np.inf
    mejor_t = None

    for i, t in enumerate(puntos):
        # Parte 1: [0,t)
        n1 = float(t)
        sumx1 = Sx[t]
        sumlog1 = Sl[t]

        # Parte 2: [t,n)
        n2 = float(n - t)
        sumx2 = Sx[n] - Sx[t]
        sumlog2 = Sl[n] - Sl[t]

        # Estimar alphas por Newton
        a1 = alpha_mle(n1, sumx1, sumlog1)
        a2 = alpha_mle(n2, sumx2, sumlog2)

        L1 = logL_gamma(n1, sumx1, sumlog1, a1)
        L2 = logL_gamma(n2, sumx2, sumlog2, a2)
        L = L1 + L2

        logL_total[i] = L

        if L > mejor:
            mejor = L
            mejor_t = int(t)

    if graficar:
        plt.figure(figsize=(12, 6))
        plt.plot(puntos, logL_total, label='Log-Verosimilitud Total')
        if mejor_t is not None:
            plt.axvline(x=mejor_t, linestyle='--', label=f'Punto Óptimo ({mejor_t})')
        plt.title('Curva de Log-Verosimilitud vs Punto de Cambio - Distribución Gamma')
        plt.xlabel('Índice del Punto de Cambio')
        plt.ylabel('Log-Verosimilitud Total')
        plt.legend()
        plt.show()

    print(f"Mayor Log Verosimilitud: {mejor}")
    print(f"Punto de transición: {mejor_t}")
    return mejor_t




# Identificación de dos puntos de transición
def encontrar_dos_puntos_cambio_verosimilitud_gamma_fast(segmento, paso, eps=1e-12, graficar=False):
    """
    Encuentra dos puntos de cambio (j y m) maximizando la log-verosimilitud total
    de 3 tramos Gamma (loc=0): [0,j), [j,m), [m,n).
    NO usa gamma.fit ni gamma.pdf.
    Mantiene la matriz log_verosimilitudes de tamaño (n_total, n_total).
    """
    x = np.asarray(segmento, dtype=float)
    n_total = len(x)
    print(f"Total de muestras: {n_total}")
    print(f"Búsqueda con un paso de: {paso}")

    # Gamma con loc=0 requiere datos estrictamente positivos
    if np.any(x <= 0):
        raise ValueError(
            "Gamma con loc=0 requiere que todos los valores sean > 0. "
            "Tu segmento tiene valores <= 0. "
            "Soluciones: aplicar shift (x - min(x) + c), o usar otra magnitud (|x|, x^2), "
            "o permitir loc libre (más lento)."
        )

    mejor_log_verosimilitud = -np.inf
    mejor_punto_j = None
    mejor_punto_m = None

    # Prefijos: Sx[k]=sum x[:k], Sl[k]=sum log(x[:k])
    Sx = np.zeros(n_total + 1, dtype=float)
    Sl = np.zeros(n_total + 1, dtype=float)
    Sx[1:] = np.cumsum(x)
    Sl[1:] = np.cumsum(np.log(x))

    # --- Estimación rápida de alpha (shape) por Newton ---
    # Resuelve: log(alpha) - digamma(alpha) = log(mean) - mean(log)
    def alpha_init(mean, meanlog):
        A = np.log(mean) - meanlog
        A = max(A, eps)
        # aproximación (Minka)
        return (3 - A + np.sqrt((A - 3)**2 + 24*A)) / (12*A)

    def alpha_mle(n, sumx, sumlog, max_iter=30, tol=1e-8):
        mean = sumx / n
        meanlog = sumlog / n
        A = np.log(mean) - meanlog
        A = max(A, eps)

        a = max(alpha_init(mean, meanlog), eps)

        for _ in range(max_iter):
            f = np.log(a) - digamma(a) - A
            fp = (1.0 / a) - polygamma(1, a)
            step = f / fp
            a_new = a - step

            if not np.isfinite(a_new) or a_new <= 0:
                a_new = max(0.5 * a, eps)

            if abs(a_new - a) < tol * a:
                a = a_new
                break
            a = a_new

        return max(a, eps)

    # Log-verosimilitud Gamma (loc=0) evaluada en el MLE del tramo [a,b)
    def logL_tramo(a, b):
        n = b - a
        if n <= 1:
            return -np.inf

        sumx = Sx[b] - Sx[a]
        sumlog = Sl[b] - Sl[a]

        # alpha MLE por Newton
        alpha = alpha_mle(n, sumx, sumlog)

        # theta MLE: theta = mean/alpha
        mean = sumx / n
        theta = max(mean / alpha, eps)

        # logL = (alpha-1)*sumlog - sumx/theta - n*(gammaln(alpha) + alpha*log(theta))
        return (alpha - 1.0) * sumlog - (sumx / theta) - n * (gammaln(alpha) + alpha * np.log(theta))

    # Rango de búsqueda para j, con paso (igual que tu versión)
    rango_j = range(10, n_total - 20, paso)

    # Mantener matriz completa (como tu versión)
    log_verosimilitudes = np.full((n_total, n_total), np.nan, dtype=float)

    for j in rango_j:
        rango_m = range(j + 10, n_total - 10, paso)
        for m in rango_m:
            # Tramos: [0,j), [j,m), [m,n)
            if j > 1 and (m - j) > 1 and (n_total - m) > 1:
                log_vero1 = logL_tramo(0, j)
                log_vero2 = logL_tramo(j, m)
                log_vero3 = logL_tramo(m, n_total)

                log_total = log_vero1 + log_vero2 + log_vero3
                log_verosimilitudes[j, m] = log_total

                if log_total > mejor_log_verosimilitud:
                    mejor_log_verosimilitud = log_total
                    mejor_punto_j = j
                    mejor_punto_m = m

    # --- Visualización de los resultados (igual que antes) ---
    if graficar:
        plt.figure(figsize=(12, 6))
        plt.imshow(
            log_verosimilitudes.T,
            origin='lower',
            extent=[0, n_total, 0, n_total],
            aspect='auto',
            cmap='viridis'
        )
        plt.colorbar(label='Log-Verosimilitud Total')

        if mejor_punto_j is not None and mejor_punto_m is not None:
            plt.scatter(
                mejor_punto_j, mejor_punto_m,
                color='red', s=100,
                label=f'Puntos Óptimos: ({mejor_punto_j}, {mejor_punto_m})'
            )
            plt.title('Mapa de Calor de Log-Verosimilitud para dos puntos de cambio (Gamma)')
            plt.legend()

        plt.xlabel('Índice del primer punto de cambio (j)')
        plt.ylabel('Índice del segundo punto de cambio (m)')
        plt.show()

    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Puntos de transición: j={mejor_punto_j}, m={mejor_punto_m}")

    return mejor_punto_j, mejor_punto_m

def encontrar_puntos_cambio_optimizada_por_refinamiento_gamma(segmento, paso_inicial, intervalo_muestras):
    """
    Encuentra dos puntos de cambio en dos fases: una búsqueda gruesa inicial
    y una búsqueda fina en un intervalo reducido.

    Args:
        segmento (np.ndarray): Array con los datos de la señal a analizar.
        paso_inicial (int): El paso (step) para la búsqueda inicial gruesa.
        intervalo_muestras (int): El número de muestras a cada lado de los
                                   puntos de cambio para la búsqueda fina.

    Returns:
        tuple: Tupla con los índices de los dos puntos de cambio óptimos (j, m).
    """
    n_total = len(segmento)
    print("--- FASE 1: BÚSQUEDA GRUESA ---")
    
    # 1. Búsqueda Gruesa (con un paso grande) para obtener puntos de cambio aproximados
    j_aprox, m_aprox = encontrar_dos_puntos_cambio_verosimilitud_gamma_fast(
        segmento, paso=paso_inicial, eps=1e-12, graficar=False
    )

    if j_aprox is None or m_aprox is None:
        print("No se encontraron puntos de cambio en la fase de búsqueda gruesa.")
        return None, None
    
    print(f"\n--- FASE 2: REFINAMIENTO ---")
    print(f"Puntos aproximados: j={j_aprox}, m={m_aprox}")

    # 2. Definir el intervalo para la búsqueda fina
    inicio_refinamiento = max(0, j_aprox - intervalo_muestras)
    fin_refinamiento = min(n_total, m_aprox + intervalo_muestras)
    
    # Extraer el sub-segmento para la búsqueda fina
    segmento_refinado = segmento[inicio_refinamiento:fin_refinamiento]

    # 3. Búsqueda Fina (con paso = 1) en el segmento refinado
    j_fino, m_fino = encontrar_dos_puntos_cambio_verosimilitud_gamma_fast(
        segmento_refinado, paso=1, eps=1e-12, graficar=False
    )
       
    # Ajustar los resultados a la posición original del segmento
    j_optimo = inicio_refinamiento + j_fino
    m_optimo = inicio_refinamiento + m_fino
    
    print(f"\nPuntos de cambio finales: j={j_optimo}, m={m_optimo}")
    return j_optimo, m_optimo


#***************************************************************************
# DISTRIBUCIÓN DE LAPLACE
#*****************************************************************************


def calcular_parametros_laplace_fast(ventana, eps_scale=1e-12):
    """
    MLE Laplace:
      loc = mediana
      scale = mean(|x - loc|)
    """
    v = np.asarray(ventana, dtype=float)
    loc = np.median(v)
    scale = np.mean(np.abs(v - loc))
    scale = max(scale, eps_scale)
    return loc, scale

def log_verosimilitud_laplace_mle_fast(n, scale):
    """
    logL en el MLE para Laplace:
      logL = -n * (log(2*scale) + 1)
    """
    return -n * (np.log(2.0 * scale) + 1.0)

#Cálculo punto máxima verosimilitud Laplace - Optimizado
def encontrar_punto_cambio_verosimilitud_laplace_fast(segmento, min_size=10, eps_scale=1e-12, graficar=True):
    segmento_combinado = np.asarray(segmento, dtype=float)
    n_total = len(segmento_combinado)
    print(f"Total Muestras: {n_total}")

    mejor_log_verosimilitud = -np.inf
    mejor_punto_cambio = None

    puntos_cambio = range(min_size, n_total - min_size)
    log_verosimilitudes = []

    for punto_cambio in puntos_cambio:
        parte1 = segmento_combinado[:punto_cambio]
        parte2 = segmento_combinado[punto_cambio:]

        n1 = len(parte1)
        n2 = len(parte2)
        if n1 <= 1 or n2 <= 1:
            log_verosimilitudes.append(np.nan)
            continue

        # MLE (cerrado) sin laplace.fit
        _, scale1 = calcular_parametros_laplace_fast(parte1, eps_scale=eps_scale)
        _, scale2 = calcular_parametros_laplace_fast(parte2, eps_scale=eps_scale)

        # logL cerrado en MLE (sin logpdf)
        log_vero1 = log_verosimilitud_laplace_mle_fast(n1, scale1)
        log_vero2 = log_verosimilitud_laplace_mle_fast(n2, scale2)
        log_total = log_vero1 + log_vero2

        log_verosimilitudes.append(log_total)

        if log_total > mejor_log_verosimilitud:
            mejor_log_verosimilitud = log_total
            mejor_punto_cambio = punto_cambio

    if graficar:
        plt.figure(figsize=(12, 6))
        plt.plot(list(puntos_cambio), log_verosimilitudes, label='Log-Verosimilitud Total')
        if mejor_punto_cambio is not None:
            plt.axvline(x=mejor_punto_cambio, linestyle='--',
                        label=f'Punto de Cambio Óptimo ({mejor_punto_cambio})')
        plt.title('Curva de Log-Verosimilitud vs Punto de Cambio - Distribución de Laplace')
        plt.xlabel('Índice del Punto de Cambio')
        plt.ylabel('Log-Verosimilitud Total')
        plt.legend()
        plt.show()

    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Punto de transición: {mejor_punto_cambio}")

    return mejor_punto_cambio

#Cálculo para de puntos con máxima verosimilitud Laplace - Optimizado

def encontrar_dos_puntos_cambio_verosimilitud_laplace_fast(segmento, paso, eps_scale=1e-12):
    """
    Encuentra dos puntos de cambio (j y m) maximizando la log-verosimilitud total
    de 3 tramos Laplace (parte1, parte2, parte3) usando MLE cerrado.
    Reutiliza:
      - calcular_parametros_laplace_fast
      - log_verosimilitud_laplace_mle_fast
    Mantiene la matriz log_verosimilitudes de tamaño (n_total, n_total).
    """
    segmento = np.asarray(segmento, dtype=float)

    n_total = len(segmento)
    print(f"Total de muestras: {n_total}")
    print(f"Búsqueda con un paso de: {paso}")

    mejor_log_verosimilitud = -np.inf
    mejor_punto_j = None
    mejor_punto_m = None

    # Rango de búsqueda para los puntos de cambio, con un paso
    rango_j = range(10, n_total - 10, paso)

    # Mantener matriz completa (como tu versión)
    log_verosimilitudes = np.full((n_total, n_total), np.nan, dtype=float)

    for j in rango_j:
        rango_m = range(j + 10, n_total - 10, paso)
        for m in rango_m:
            parte1 = segmento[:j]
            parte2 = segmento[j:m]
            parte3 = segmento[m:]

            if len(parte1) > 1 and len(parte2) > 1 and len(parte3) > 1:
                try:
                    # MLE Laplace (cerrado): loc, scale
                    _, scale1 = calcular_parametros_laplace_fast(parte1, eps_scale=eps_scale)
                    _, scale2 = calcular_parametros_laplace_fast(parte2, eps_scale=eps_scale)
                    _, scale3 = calcular_parametros_laplace_fast(parte3, eps_scale=eps_scale)

                    # logL en el MLE (cerrado)
                    log_vero1 = log_verosimilitud_laplace_mle_fast(len(parte1), scale1)
                    log_vero2 = log_verosimilitud_laplace_mle_fast(len(parte2), scale2)
                    log_vero3 = log_verosimilitud_laplace_mle_fast(len(parte3), scale3)

                    log_verosimilitud_total = log_vero1 + log_vero2 + log_vero3
                    log_verosimilitudes[j, m] = log_verosimilitud_total

                    if log_verosimilitud_total > mejor_log_verosimilitud:
                        mejor_log_verosimilitud = log_verosimilitud_total
                        mejor_punto_j = j
                        mejor_punto_m = m

                except Exception:
                    continue

    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Puntos de transición: j={mejor_punto_j}, m={mejor_punto_m}")

    return mejor_punto_j, mejor_punto_m


# Maximización de la función de verosimilitud distribución de Laplace con dos puntos, refinado
def encontrar_puntos_cambio_optimizada_por_refinamiento_laplace_fast(segmento, paso_inicial, intervalo_muestras):
    """
    Encuentra dos puntos de cambio en dos fases: una búsqueda gruesa inicial
    y una búsqueda fina en un intervalo reducido.

    Args:
        segmento (np.ndarray): Array con los datos de la señal a analizar.
        paso_inicial (int): El paso (step) para la búsqueda inicial gruesa.
        intervalo_muestras (int): El número de muestras a cada lado de los
                                   puntos de cambio para la búsqueda fina.

    Returns:
        tuple: Tupla con los índices de los dos puntos de cambio óptimos (j, m).
    """
    n_total = len(segmento)
    print("--- FASE 1: BÚSQUEDA GRUESA ---")
    
    # 1. Búsqueda Gruesa (con un paso grande) para obtener puntos de cambio aproximados
    j_aprox, m_aprox = encontrar_dos_puntos_cambio_verosimilitud_laplace_fast(segmento, paso=paso_inicial, eps_scale=1e-12)

    if j_aprox is None or m_aprox is None:
        print("No se encontraron puntos de cambio en la fase de búsqueda gruesa.")
        return None, None
    
    print(f"\n--- FASE 2: REFINAMIENTO ---")
    print(f"Puntos aproximados: j={j_aprox}, m={m_aprox}")

    # 2. Definir el intervalo para la búsqueda fina
    # Calcular el inicio y el final del segmento de interés
    inicio_refinamiento = max(0, j_aprox - intervalo_muestras)
    fin_refinamiento = min(n_total, m_aprox + intervalo_muestras)
    
    # Extraer el sub-segmento para la búsqueda fina
    segmento_refinado = segmento[inicio_refinamiento:fin_refinamiento]

    # Ajustar los puntos de cambio dentro del segmento refinado
    # El primer punto de cambio se buscará a partir de inicio_refinamiento + 10
    # El segundo punto de cambio se buscará a partir del primer punto de cambio + 10
   # j_search_range = range(10, (m_aprox - inicio_refinamiento) + intervalo_muestras - 10)
   # m_search_range = range(20, (fin_refinamiento - inicio_refinamiento) - 10)

    # 3. Búsqueda Fina (con paso = 1) en el segmento refinado
    j_fino, m_fino = encontrar_dos_puntos_cambio_verosimilitud_laplace_fast(segmento_refinado, paso=1, eps_scale=1e-12)
       
    
    # Ajustar los resultados a la posición original del segmento
    j_optimo = inicio_refinamiento + j_fino
    m_optimo = inicio_refinamiento + m_fino
    
    print(f"\nPuntos de cambio finales: j={j_optimo}, m={m_optimo}")
    return j_optimo, m_optimo



#***************************
# DISTRIBUCIÓN t-Student
#***************************

def calcular_parametros_t_student(ventana):
    """
    Ajusta una distribución t de Student a una ventana de datos.

    Args:
        ventana (np.array): Segmento de datos de la señal.

    Returns:
        tuple: Parámetros de la distribución t de Student (grados de libertad, localización, escala).
    """
    # 'fit' de scipy.stats.t ajusta los 3 parámetros: df (grados de libertad),
    # loc (localización) y scale (escala).
    df, loc, scale = t.fit(ventana)
    return df, loc, scale

def negativo_log_verosimilitud_t_student(ventana, df, loc, scale, epsilon=1e-10):
    """
    Calcula el negativo de la log-verosimilitud para una ventana de datos
    usando los parámetros de la distribución t de Student.

    Args:
        ventana (np.array): Segmento de datos de la señal.
        df (float): Parámetro de grados de libertad (nu) de la distribución.
        loc (float): Parámetro de localización (mu) de la distribución.
        scale (float): Parámetro de escala (sigma) de la distribución.
        epsilon (float): Pequeño valor para evitar logaritmos de cero.

    Returns:
        float: El valor de la log-verosimilitud.
    """
    
    # De la misma manera, utilizamos 'logpdf' para un cálculo vectorial y eficiente.
    log_likelihoods = t.logpdf(ventana, df, loc, scale)
    
    # Sumamos los logaritmos, ignorando valores que podrían ser infinitos.
    total_log_likelihood = np.sum(log_likelihoods[np.isfinite(log_likelihoods)])
    
    '''
    for z in ventana:
        # Evaluamos la función de densidad de probabilidad Normal para el valor z
        pdf_value = t.pdf(z, loc, scale)
        # Si la PDF es cero, la corregimos para evitar logaritmos de cero
        pdf_value = max(pdf_value, epsilon)
        # Sumamos el logaritmo de la PDF a la log-verosimilitud total
        log_likelihood += np.log(pdf_value)
        
    return log_likelihood
    '''
    return total_log_likelihood

# Maximización de la función de verosimilitud distribución t-student con un punto

def encontrar_punto_cambio_verosimilitud_tstudent_v2(segmento):
    """
    Encuentra el punto de cambio del segmento maximizando la log-verosimilitud.

    Args:
        segmento => información del archivo con la señal a analizar
        n_looks_fijo (float, optional): Valor fijo para el número de looks (n). Defaults to None.

    Returns:
        int: El índice del punto de cambio en el segmento combinado (inicio en 0).
             Retorna None si ocurre un error en la optimización.
    """
    segmento_combinado = segmento
    n_total = len(segmento_combinado)
    print(f"Total Muestras: {n_total}")
    mejor_log_verosimilitud = -np.inf
    mejor_punto_cambio = None
    
    # Lista para almacenar los valores de verosimilitud para el gráfico
    log_verosimilitudes = []
    puntos_cambio=range(10, n_total-10)

    # Iterar sobre todos los posibles puntos de cambio dentro del segmento combinado
    # Excluimos los extremos para asegurar que haya datos en ambas partes
    for punto_cambio in puntos_cambio:
        parte1 = segmento_combinado[:punto_cambio]
        parte2 = segmento_combinado[punto_cambio:]

        if len(parte1) > 0 and len(parte2) > 0:
            df1,loc1, scale1 = calcular_parametros_t_student(parte1)
            df2,loc2, scale2 = calcular_parametros_t_student(parte2)

            if loc1 is not None and scale1 is not None and loc2 is not None and scale2 is not None:
                log_vero1 = negativo_log_verosimilitud_t_student(parte1, df1,loc1, scale1)
                log_vero2 = negativo_log_verosimilitud_t_student(parte2, df2,loc2, scale2)
                log_verosimilitud_total = log_vero1 + log_vero2
                #print(f"Punto de cambio: {punto_cambio}, Media 1:{loc1}, Media 2:{loc2}, Log-vero1: {log_vero1}, Log-vero2: {log_vero2}, Log-vero Total: {log_verosimilitud_total}")
                
                # Almacenar el valor para el gráfico
                log_verosimilitudes.append(log_verosimilitud_total)
            
                if log_verosimilitud_total > mejor_log_verosimilitud:
                    mejor_log_verosimilitud = log_verosimilitud_total
                    mejor_punto_cambio = punto_cambio
            
            else:
                print(f"Fallo al estimar parámetros en el punto de cambio: {punto_cambio}")        
    
    # Graficar la curva de verosimilitud
    plt.figure(figsize=(12, 6))
    plt.plot(puntos_cambio, log_verosimilitudes, label='Log-Verosimilitud Total')
    
    # Marcar el punto de cambio óptimo
    if mejor_punto_cambio is not None:
        plt.axvline(x=mejor_punto_cambio, linestyle='--', label=f'Punto de Cambio Óptimo ({mejor_punto_cambio})')
    
    
    plt.title('Curva de Log-Verosimilitud en función del Punto de Cambio - Dstribución t-Student')
    plt.xlabel('Índice del Punto de Cambio')
    plt.ylabel('Log-Verosimilitud Total')
    
    plt.legend()
    plt.show()

    
    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Punto de transición: {mejor_punto_cambio}")
    #print("Corrí versión 2 con 100")

   
    return mejor_punto_cambio   

    
    
# Maximización de la función de verosimilitud distribución t-student con dos puntos

def encontrar_dos_puntos_cambio_verosimilitud_testudent(segmento, paso):
    """
    Encuentra dos puntos de cambio (j y m) en una señal de forma más rápida
    usando un paso de submuestreo.
    
    Args:
        segmento (np.ndarray): Array con los datos de la señal.
        paso (int): Número de muestras a saltar en cada iteración.
                    Un valor de 1 (por defecto) es la búsqueda exhaustiva.
                    Un valor > 1 acelera el proceso.

    Returns:
        tuple: Tupla con los índices de los dos puntos de cambio óptimos (j, m).
    """
    n_total = len(segmento)
    print(f"Total de muestras: {n_total}")
    print(f"Búsqueda con un paso de: {paso}")
    
    mejor_log_verosimilitud = -np.inf
    mejor_punto_j = None
    mejor_punto_m = None
    
    # Rango de búsqueda para los puntos de cambio, con un paso
    rango_j = range(10, n_total - 20, paso)
    
    log_verosimilitudes = np.full((n_total, n_total), np.nan)
    
    for j in rango_j:
        rango_m = range(j + 10, n_total - 10, paso)
        for m in rango_m:
            parte1 = segmento[:j]
            parte2 = segmento[j:m]
            parte3 = segmento[m:]
            
            if len(parte1) > 0 and len(parte2) > 0 and len(parte3) > 0:
                try:
                    df1, loc1, scale1 = calcular_parametros_t_student(parte1)
                    df2, loc2, scale2 = calcular_parametros_t_student(parte2)
                    df3, loc3, scale3 = calcular_parametros_t_student(parte3)
                    
                    log_vero1 = negativo_log_verosimilitud_t_student(parte1, df1, loc1, scale1)
                    log_vero2 = negativo_log_verosimilitud_t_student(parte2, df2, loc2, scale2)
                    log_vero3 = negativo_log_verosimilitud_t_student(parte3, df3, loc3, scale3)
                    
                    log_verosimilitud_total = log_vero1 + log_vero2 + log_vero3
                    
                    log_verosimilitudes[j, m] = log_verosimilitud_total
                    
                    if log_verosimilitud_total > mejor_log_verosimilitud:
                        mejor_log_verosimilitud = log_verosimilitud_total
                        mejor_punto_j = j
                        mejor_punto_m = m
                
                except Exception as e:
                    continue
    
    '''
    # --- Visualización de los resultados ---
    # ... (el código para el mapa de calor es el mismo) ...
    plt.figure(figsize=(12, 6))
    plt.imshow(log_verosimilitudes.T, origin='lower', extent=[0, n_total, 0, n_total], aspect='auto', cmap='viridis')
    plt.colorbar(label='Log-Verosimilitud Total')
    
    if mejor_punto_j is not None and mejor_punto_m is not None:
        plt.scatter(mejor_punto_j, mejor_punto_m, color='red', s=100, label=f'Puntos Óptimos: ({mejor_punto_j}, {mejor_punto_m})')
        plt.title(f'Mapa de Calor de Log-Verosimilitud para dos puntos de cambio')
        plt.legend()
    
    plt.xlabel('Índice del primer punto de cambio (j)')
    plt.ylabel('Índice del segundo punto de cambio (m)')
    plt.show()
    '''
    print(f"Mayor Log Verosimilitud: {mejor_log_verosimilitud}")
    print(f"Puntos de transición: j={mejor_punto_j}, m={mejor_punto_m}")
    
    return mejor_punto_j, mejor_punto_m

# Maximización de la función de verosimilitud distribución de Laplace con dos puntos, refinado
def encontrar_puntos_cambio_optimizada_por_refinamiento_t_student(segmento, paso_inicial, intervalo_muestras):
    """
    Encuentra dos puntos de cambio en dos fases: una búsqueda gruesa inicial
    y una búsqueda fina en un intervalo reducido.

    Args:
        segmento (np.ndarray): Array con los datos de la señal a analizar.
        paso_inicial (int): El paso (step) para la búsqueda inicial gruesa.
        intervalo_muestras (int): El número de muestras a cada lado de los
                                   puntos de cambio para la búsqueda fina.

    Returns:
        tuple: Tupla con los índices de los dos puntos de cambio óptimos (j, m).
    """
    n_total = len(segmento)
    print("--- FASE 1: BÚSQUEDA GRUESA ---")
    
    # 1. Búsqueda Gruesa (con un paso grande) para obtener puntos de cambio aproximados
    j_aprox, m_aprox = encontrar_dos_puntos_cambio_verosimilitud_testudent(segmento, paso=paso_inicial)

    if j_aprox is None or m_aprox is None:
        print("No se encontraron puntos de cambio en la fase de búsqueda gruesa.")
        return None, None
    
    print(f"\n--- FASE 2: REFINAMIENTO ---")
    print(f"Puntos aproximados: j={j_aprox}, m={m_aprox}")

    # 2. Definir el intervalo para la búsqueda fina
    # Calcular el inicio y el final del segmento de interés
    inicio_refinamiento = max(0, j_aprox - intervalo_muestras)
    fin_refinamiento = min(n_total, m_aprox + intervalo_muestras)
    
    # Extraer el sub-segmento para la búsqueda fina
    segmento_refinado = segmento[inicio_refinamiento:fin_refinamiento]

    # Ajustar los puntos de cambio dentro del segmento refinado
    # El primer punto de cambio se buscará a partir de inicio_refinamiento + 10
    # El segundo punto de cambio se buscará a partir del primer punto de cambio + 10
   # j_search_range = range(10, (m_aprox - inicio_refinamiento) + intervalo_muestras - 10)
   # m_search_range = range(20, (fin_refinamiento - inicio_refinamiento) - 10)

    # 3. Búsqueda Fina (con paso = 1) en el segmento refinado
    j_fino, m_fino = encontrar_dos_puntos_cambio_verosimilitud_testudent(segmento_refinado,paso=1)
       
    
    # Ajustar los resultados a la posición original del segmento
    j_optimo = inicio_refinamiento + j_fino
    m_optimo = inicio_refinamiento + m_fino
    
    print(f"\nPuntos de cambio finales: j={j_optimo}, m={m_optimo}")
    return j_optimo, m_optimo
# %%
