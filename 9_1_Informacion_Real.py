
'''
OBJETIVO
Construir 1 archivo CSV por cada PS300S0X.mat con las siguientes columnas:
- numero_muestra
- tiempo_s
- stim
- trial
- flash
- señal para cada uno de los 8 canales

'''

#%%
# --- LIBRERÍAS ---
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io

#%%
# FUNCIONES
def to_numpy(x):
    return np.array(x) if not isinstance(x, np.ndarray) else x

def get_struct_field(d, name):
    """
    Devuelve el campo 'name' desde 'd' que puede venir como:
    - dict tipo scipy.io.loadmat
    - objeto tipo struct (con atributo)
    - array 0D/1D que envuelve el struct
    """
    if d is None:
        return None
    # Caso array que envuelve struct (típico (1,1))
    if isinstance(d, np.ndarray) and getattr(d, "dtype", None) is not None and d.dtype.names:
        d = d.squeeze()
        return d[name] if name in d.dtype.names else None
    if isinstance(d, dict):
        return d.get(name, None)
    # Objeto con atributos
    if hasattr(d, name):
        return getattr(d, name)
    # Último recurso: intentar como dict de dtype.names
    if hasattr(d, 'dtype') and getattr(d.dtype, 'names', None):
        try:
            return d[name]
        except Exception:
            return None
    return None

def squeeze_scalar(x):
    arr = np.array(x)
    if arr.size == 1:
        try:
            return float(arr.squeeze())
        except Exception:
            return arr.squeeze()
    return arr

def ensure_int_1d(x):
    a = np.array(x).reshape(-1)
    return a.astype(int)

#%%
# --- Función principal por archivo ---
def procesar_mat_a_csv(file_path: Path, exports_root: Path = Path('data_csv')) -> Path:
    """
    Lee un .mat de P300 y genera el CSV por muestra en exports_root/<stem>_per_sample.csv.
    Devuelve la ruta al CSV generado.
    """
    if not file_path.exists():
        raise FileNotFoundError(f'No se encontró: {file_path}')

    # Cargar .mat (squeeze facilita structs tipo MATLAB)
    mat = scipy.io.loadmat(str(file_path), squeeze_me=True, struct_as_record=False)

    # Señal (preferir data.X; fallback samples)
    data_obj = mat.get('data', None)
    X = None
    if data_obj is not None:
        X = get_struct_field(data_obj, 'X')  # EEG (samples x channels)
    if X is None and 'samples' in mat:
        X = mat['samples']

    X = to_numpy(X)
    if X is None or X.ndim != 2:
        raise ValueError("No pude encontrar una matriz de EEG 2D en data.X ni en 'samples'.")

    num_samples, num_channels = X.shape

    # Nombres de canales
    ch_names = None
    if 'channelNames' in mat:
        ch_raw = mat['channelNames']
        if isinstance(ch_raw, np.ndarray) and ch_raw.dtype == object:
            ch_names = []
            for elem in ch_raw.reshape(-1):
                if isinstance(elem, (str, bytes)):
                    ch_names.append(elem.decode() if isinstance(elem, bytes) else elem)
                elif isinstance(elem, np.ndarray) and elem.dtype.kind in {'U','S'}:
                    ch_names.append(''.join(elem.reshape(-1).tolist()))
                else:
                    ch_names.append(str(elem))
        elif isinstance(ch_raw, np.ndarray) and ch_raw.dtype.kind in {'U','S'}:
            arr = np.array(ch_raw)
            if arr.ndim == 2:
                ch_names = [''.join(row).strip() for row in arr]
            else:
                ch_names = [''.join(arr.reshape(-1).tolist()).strip()]
    if ch_names is None or len(ch_names) != num_channels:
        ch_names = [f'ch_{i+1}' for i in range(num_channels)]

    # Tiempo
    time_s = None
    if 'sampleTime' in mat:
        t = np.squeeze(np.array(mat['sampleTime']))
        if t.shape[0] == num_samples:
            time_s = t.astype(float)

    Fs = None
    if 'Fs' in mat:
        Fs = squeeze_scalar(mat['Fs'])
        if isinstance(Fs, (int, float)) and time_s is None:
            time_s = np.arange(num_samples, dtype=float) / float(Fs)

    if time_s is None:
        time_col_name = 'sample_idx'
        time_vals = np.arange(num_samples, dtype=int)
    else:
        time_col_name = 'tiempo_s'
        time_vals = time_s

    # Construir columnas trial / stim / flash desde data.trial y data.flash
    trial_col = np.full(num_samples, np.nan)
    stim_col = np.full(num_samples, np.nan)
    flash_col = np.full(num_samples, np.nan)

    # TRIALS: data.trial = inicios de trial (1-based)
    trial_idx = None
    if data_obj is not None:
        trial_idx = get_struct_field(data_obj, 'trial')
    if trial_idx is None and 'Trials' in mat:
        trial_idx = mat['Trials']

    if trial_idx is not None:
        trial_idx = ensure_int_1d(trial_idx)
        # Convertir a 0-based
        trial_starts = np.clip(trial_idx - 1, 0, num_samples - 1)
        trial_starts = np.sort(trial_starts)
        # Asignar número de trial por rangos
        for i, start in enumerate(trial_starts):
            end = trial_starts[i+1] if i+1 < len(trial_starts) else num_samples
            trial_col[start:end] = i + 1  # trials numerados desde 1

    # FLASHES: data.flash = [sample_id, duration, stimulation, hit]
    flash_mat = None
    if data_obj is not None:
        flash_mat = get_struct_field(data_obj, 'flash')

    if flash_mat is not None:
        fm = np.array(flash_mat)
        if fm.ndim == 1:
            fm = fm.reshape(1, -1)
        if fm.shape[1] >= 4:
            # sample_id es el índice de inicio del flash
            sample_id = fm[:, 0].astype(int) - 1  # Convertir a 0-based
            # duration  = fm[:, 1].astype(int) # No se usa la duración
            stimulation = fm[:, 2].astype(float)  # 1..12
            hit = fm[:, 3].astype(float)          # 0/1

            # CORRECCIÓN CLAVE: Marcar el estímulo SOLO en el punto de inicio (s0)
            for s0, stim_id, h in zip(sample_id, stimulation, hit):
                # Asegurar que el índice no esté fuera del límite
                if 0 <= s0 < num_samples:
                    stim_col[s0]  = stim_id
                    flash_col[s0] = h
    # Si no hay data.flash, no se completa stim/flash.

    # --- DataFrame final  ---
    
    df = pd.DataFrame({
        'numero_muestra': np.arange(num_samples, dtype=int),
        time_col_name: time_vals,
        'stim': stim_col,  # id de estimulación activo en ese sample (NaN si no hay flash)
        'trial': trial_col, # número de trial (NaN si fuera de rango)
        'flash': flash_col # 1 si "hit", 0 si "nohit", NaN si sin flash
    })

    # Agregar canales
    for i, ch in enumerate(ch_names):
        df[ch] = X[:, i]
    stem = file_path.stem 
    exports_root.mkdir(parents=True, exist_ok=True)
    out_csv = exports_root / f'{stem}_per_sample.csv' 
    df.to_csv(out_csv, index=False, sep=',')

    return out_csv

#%%
#  --- Ejecutar para todos los .mat en data/
def main():
    data_dir = Path('data')
    exports_root = Path(r'7_data_real_csv/1_informacion_original')
    mat_files = sorted(data_dir.glob('*.mat'))

    if not mat_files:
        print("No se encontraron archivos .mat en 'data/'.")
        return

    print(f"Encontrados {len(mat_files)} archivos .mat en {data_dir.resolve()}")
    for fp in mat_files:
        try:
            out_csv = procesar_mat_a_csv(fp, exports_root=exports_root)
            print(f"OK: {fp.name} -> {out_csv}")
        except Exception as e:
            print(f"ERROR procesando {fp.name}: {e}")

#%%
if __name__ == "__main__":
    main()

# %%
