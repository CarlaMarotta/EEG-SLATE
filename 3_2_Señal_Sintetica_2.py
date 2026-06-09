'''
OBJETIVO => armar una señal totalmente sintética que permita corroborar que el código del algoritmo de Juliana funciona
correctamente.
Se trata de una señal de 2 segundos con Fs = 250hz cuyos datos responden a una distribución normal cuya media cambia en forma abrupta
dos veces a la largo de la misma señal


IMPORTANTE:

- Cambiar el valor de "n_partes" en la función generate_signal y en la construcción de la señal
para mover el punto en el que cambia la distribución

- Cambiar el nombre del archivo en el que se guarda la señal para no pisar señales anteriores
'''


#%%
#LIBRERÍA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os 

#%%
#FUNCIONES
def generate_signal(fs, duration, mu1, mu2, mu3, sigma, cambio1_muestras, cambio2_muestras):
    """
    Genera una señal con 3 segmentos de media diferente y de tamaño flexible.

    Args:
        fs (int): Frecuencia de muestreo (Hz).
        duration (float): Duración total de la señal (segundos).
        mu1 (float): Media del primer segmento.
        mu2 (float): Media del segundo segmento.
        mu3 (float): Media del tercer segmento.
        sigma (float): Desviación estándar común.
        cambio1_muestras (int): Número de muestras del primer segmento.
        cambio2_muestras (int): Número de muestras del segundo segmento.
    
    Returns:
        tuple: Vector de tiempo y vector de señal.
    """
    n_samples = int(fs * duration)
    
    # Validar que los puntos de cambio sean válidos
    if cambio1_muestras < 0 or cambio2_muestras < 0 or cambio1_muestras + cambio2_muestras >= n_samples:
        raise ValueError(
            "Los tamaños de los segmentos de cambio no son válidos. La suma debe ser menor que el total de muestras."
        )
    
    # Calcular la longitud de cada segmento
    len_segmento1 = cambio1_muestras
    len_segmento2 = cambio2_muestras
    len_segmento3 = n_samples - len_segmento1 - len_segmento2
    
    # Generar los tres segmentos
    sig1 = np.random.normal(loc=mu1, scale=sigma, size=len_segmento1)
    sig2 = np.random.normal(loc=mu2, scale=sigma, size=len_segmento2)
    sig3 = np.random.normal(loc=mu3, scale=sigma, size=len_segmento3)
    
    # Unir las tres partes en una sola señal
    signal = np.concatenate((sig1, sig2, sig3))
    
    # Crear el vector de tiempo
    time = np.arange(n_samples) / fs
    
    print(f"Número de muestras: {len(signal)}")
    print(f"Número de muestras seg 1: {len_segmento1}")
    print(f"Número de muestras seg 1: {len_segmento2}")
    print(f"Número de muestras seg 1: {len_segmento3}")
    
    return time, signal

#%%
# --- CONSTRUCCIÓN DE LA SEÑAL  ---
if __name__ == "__main__":
    # Parámetros configurables
    fs = 250 # Frecuencia de muestreo (Hz)
    duration = 2.0  # Duración de la señal (segundos)
    n_samples = int(fs * duration) # 500 muestras en total
    
    # Puntos de cambio en muestras (puedes cambiarlos)
    cambio1_muestras = int(n_samples//4) # muestras del primer segmento
    cambio2_muestras = int(n_samples//4) # muestra del segundo segmento
    
    # Medias para cada segmento
    mu1 = 5.0 
    mu2 = 10.0 
    mu3 = 5.0 
    sigma = 1.0
    
    # Generar señal
    time, signal = generate_signal(
        fs, duration, mu1, mu2, mu3, sigma, cambio1_muestras, cambio2_muestras
    )
    
    # ... (El resto del código para guardar y graficar sigue igual) ...

    # Guardar en CSV
    df = pd.DataFrame({
        'time': time,
        'amplitude': signal
    })
    
    output_path = r'3_Rdos_señal_sintetica_2/signal_2_1.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # Graficar
    # Graficar
    plt.figure(figsize=(8, 4))

    # NUEVO: vector de número de muestra
    muestras = np.arange(len(signal))


    plt.plot(muestras, signal)
    plt.axvline(x=cambio1_muestras, color='red', linestyle='--', label='Primer cambio de media')
    plt.axvline(x=(cambio1_muestras + cambio2_muestras), color='orange', linestyle='--', label='Segundo cambio de media')

    y_pos = np.min(signal) - 0.3

    plt.text(cambio1_muestras, y_pos, f'{cambio1_muestras}', color='red', ha='center')
    plt.text(cambio1_muestras + cambio2_muestras, y_pos,
            f'{cambio1_muestras + cambio2_muestras}', color='orange', ha='center')
    
    plt.xlabel("Número de muestra")
    plt.ylabel("Amplitud")
    plt.title("Señal sintética con 3 segmentos de tamaño flexible")
    plt.legend()
    plt.show()


    '''
   
    plt.figure(figsize=(8, 4))
    plt.plot(time, signal)
    plt.axvline(x=cambio1_muestras / fs, color='red', linestyle='--', label='Primer cambio de media')
    plt.axvline(x=(cambio1_muestras + cambio2_muestras) / fs, color='orange', linestyle='--', label='Segundo cambio de media')
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.title("Señal sintética con 3 segmentos de tamaño flexible")
    plt.legend()
    plt.show()
    
     '''
# %%
