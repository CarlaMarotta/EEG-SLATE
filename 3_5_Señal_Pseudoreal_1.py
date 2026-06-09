
'''
OBJTIVO: crear señales pseudo reales a partir de una señal basal y un tamplate con un ERP real extraído de una señal real.
La idea es poder cambiar el tamaño del ERP para evaluar hasta qué punto el algoritmo identifica o no el ERP. 
Las señales quedan almacenadas en archivos csv con el fin de utilizarlas luego para detección de uno o dos puntos y promediado.

El template permite seleccionar un único canal y decidir si se quiere o no aplicar filtros a la señal creada.

Importante!!! => hay que modificar el nombre de la carpeta si se quieren generar diferentes opciones para no pisar las señales creadas



'''
#%%
# LIBRERÍAS
import os
import numpy as np
import pandas as pd
import scipy.io
import mne
import matplotlib.pyplot as plt

mne.set_log_level('WARNING')


#%%
# PARÁMETROS

# Archivos
FILE_BASAL = 'data_pseudoreal/p300-subject-25.mat'
FILE_ERP   = 'data_pseudoreal/ERPTemplate.mat'

# Canal
ch_names_all = ['Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz']
canal_objetivo = 'Cz'
ch_idx = ch_names_all.index(canal_objetivo)

# Segmentación
FS = 250
SEG_LEN = 500          # 2 s
ERP_LEN = 250          # plantilla
NUM_SEGMENTOS = 50     # <-- parámetro
SEED = 42

# Escalas de ERP (podés poner una lista para barrer tamaños)
erp_sizes = [1]     # ej: [0.2, 0.4, 0.6, ..., 2.0]

# Filtros (opción B realista)
APLICAR_FILTROS = True

NOTCH_FREQ = 50.0
QUALITY_FACTOR = 30.0
NOTCH_WIDTH = NOTCH_FREQ / QUALITY_FACTOR  # ~1.67 Hz

LOWCUT = 0.5
HIGHCUT = 30.0
ORDER = 4

# Salida
OUTPUT_DIR = r'6_Rdos_Señal_PseudoReal_1/Filtradas/Size_1'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cantidad de ejemplos a graficar
N_EJEMPLOS_GRAFICAR = 4

rng = np.random.default_rng(SEED)


#%%
# FUNCIONES
def aplicar_filtros_mne_1canal(x, fs=250):
    """
    Aplica Notch + Pasa-banda usando MNE a una señal 1D (1 canal).
    Devuelve la señal filtrada (1D).
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)  # (n,1)

    info = mne.create_info(ch_names=['eeg'], sfreq=fs, ch_types=['eeg'])
    raw = mne.io.RawArray(x.T, info)

    # Notch
    raw.notch_filter(freqs=NOTCH_FREQ, notch_widths=NOTCH_WIDTH,
                     method='iir', iir_params={'order': 4, 'ftype': 'butter'})

    # Pasa-banda
    raw.filter(l_freq=LOWCUT, h_freq=HIGHCUT, method='iir',
               iir_params={'order': ORDER, 'ftype': 'butter'})

    y = raw.get_data(picks=[0]).reshape(-1)
    return y


def cargar_erp_template_1canal(file_erp, ch_idx):
    """
    Carga el ERPTemplate y devuelve erp_wave (250,) para el canal elegido.
    Usa tu indexing original.
    """
    mat = scipy.io.loadmat(file_erp)
    routput = mat['routput']

    erptemplate1 = routput[0][7][0][1][0][0][0][7]  # (256, 8) aprox

    # downsample 256 -> 250 (como ya lo venías haciendo)
    erptemplate1 = np.delete(erptemplate1, range(0, 256, 43), 0)  # (250, 8)

    erp_wave = erptemplate1[:, ch_idx].astype(float).reshape(-1)
    valor_maximo = np.max(erp_wave)
    muestra_maximo = np.argmax(erp_wave)
    
    print(f"Valor máximo ERP: {valor_maximo:.4f}")
    print(f"Muestra del máximo: {muestra_maximo}")

    assert erp_wave.shape == (ERP_LEN,), f"ERP debe ser (250,), obtuve {erp_wave.shape}"
    return erp_wave


def cargar_basal_1canal(file_basal, ch_idx):
    mat = scipy.io.loadmat(file_basal)
    signal_full = mat['data'][0][0][0]  # (n_muestras, 8)
    basal = signal_full[:, ch_idx].astype(float).reshape(-1)
    return basal


#%%
# 1) CARGA ERP + GRAFICAR TEMPLATE
erp_wave = cargar_erp_template_1canal(FILE_ERP, ch_idx)

plt.figure(figsize=(10, 4))
plt.plot(erp_wave)
plt.title(f"ERP template usado (canal {canal_objetivo}) - {ERP_LEN} muestras")
plt.xlabel("Muestra")
plt.ylabel("Amplitud")
plt.show()


#%%
# 2) CARGA BASAL
basal = cargar_basal_1canal(FILE_BASAL, ch_idx)
n_total = basal.size
if n_total < SEG_LEN:
    raise ValueError(f"La señal basal tiene {n_total} muestras y necesito al menos {SEG_LEN}.")


#%%
# 3) GENERAR + GUARDAR
ejemplos = []  # para graficar: (basal_seg, final_seg, erp_start, basal_start, erp_size)

seg_counter = 0
for erp_size in erp_sizes:
    for k in range(NUM_SEGMENTOS):
        # Elegir inicio aleatorio del segmento basal
        basal_start = int(rng.integers(0, n_total - SEG_LEN + 1))
        basal_seg = basal[basal_start:basal_start + SEG_LEN].copy()

        # Insertar ERP en posición aleatoria dentro del segmento
        erp_start = int(rng.integers(0, SEG_LEN - ERP_LEN + 1))
        seg_con_erp = basal_seg.copy()
        seg_con_erp[erp_start:erp_start + ERP_LEN] += erp_size * erp_wave

        # Opción B (realista): filtrar DESPUÉS de insertar
        if APLICAR_FILTROS:
            final_seg = aplicar_filtros_mne_1canal(seg_con_erp, fs=FS)
        else:
            final_seg = seg_con_erp

        # Guardar CSV (solo el segmento final)
        df = pd.DataFrame({
            "amplitude": final_seg,
            "erp_start": np.full(SEG_LEN, erp_start, dtype=int),
            "basal_start": np.full(SEG_LEN, basal_start, dtype=int),
            "erp_size": np.full(SEG_LEN, float(erp_size))
        })

        out_path = os.path.join(
            OUTPUT_DIR,
            f"segment_{seg_counter:04d}_{canal_objetivo}_size{erp_size:.3f}.csv"
        )
        df.to_csv(out_path, index=False)

        # Guardar ejemplos para graficar
        if len(ejemplos) < N_EJEMPLOS_GRAFICAR:
            ejemplos.append((basal_seg, final_seg, erp_start, basal_start, erp_size))

        seg_counter += 1

print(f"Listo: guardados {seg_counter} segmentos en '{OUTPUT_DIR}' (canal {canal_objetivo}).")
print(f"Filtros aplicados: {APLICAR_FILTROS}")



# %%
# 4) GRAFICAR 4 EJEMPLOS EN UNA SOLA FIGURA
n_ej = len(ejemplos)
fig, axes = plt.subplots(
    nrows=n_ej,
    ncols=1,
    figsize=(14, 3.5 * n_ej),
    sharex=True
)

# Si hay un solo eje, lo convertimos en lista para uniformidad
if n_ej == 1:
    axes = [axes]

for i, (basal_seg, final_seg, erp_start, basal_start, erp_size) in enumerate(ejemplos):
    ax = axes[i]

    ax.plot(basal_seg, label="Basal (sin ERP)", alpha=0.7)
    ax.plot(
        final_seg,
        label=("Final (ERP + filtrado)" if APLICAR_FILTROS else "Final (ERP sin filtrar)"),
        alpha=0.9
    )

    # Marcar inicio y fin del ERP
    ax.axvline(erp_start, linestyle="--", linewidth=1.2, label="Inicio ERP")
    ax.axvline(erp_start + ERP_LEN, linestyle="--", linewidth=1.2, label="Fin ERP")

    ax.set_title(
        f"Ejemplo {i+1} | basal_start={basal_start} | erp_size={erp_size}",
        fontsize=11
    )
    ax.set_ylabel("Amplitud")
    ax.grid(True, alpha=0.3)

    # Solo el primer subplot muestra la leyenda completa
    if i == 0:
        ax.legend(loc="upper right")

axes[-1].set_xlabel("Muestra")

plt.tight_layout()
plt.show()




