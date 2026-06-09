'''
Este script busca exclusivamente calcular la correlación entre el ERP real incorporado
en las señales pseudo reales y el promedio obtenido en cada uno de los escenarios.

Los promedios se encuentran en el archivo Promedios.xlsx,  para lo cual se cortaron a 250 muestras.
Esto se hizo tomando el punto de alineación como punto central.  Es un supuesto.
Para el promedio no alineado, se tomó como refrencia el segmento que se ven en el  promedio del ERP con multiplicador 10 en
donde se ve claramente en donde se ubica el ERP.


'''



#%%
import numpy as np
import pandas as pd
import scipy.io
import os

#%%
FILE_ERP = 'data_pseudoreal/ERPTemplate.mat'
FILE_PROMEDIOS = '10_Rdos_alineacion_UnPunto/Promedios.xlsx'

ch_names_all = ['Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz']
canal_objetivo = 'Cz'
ch_idx = ch_names_all.index(canal_objetivo)

def cargar_erp_template_1canal(file_erp, ch_idx):
    mat = scipy.io.loadmat(file_erp)
    routput = mat['routput']

    erptemplate1 = routput[0][7][0][1][0][0][0][7]

    # downsample 256 -> 250
    erptemplate1 = np.delete(erptemplate1, range(0, 256, 43), 0)

    erp_wave = erptemplate1[:, ch_idx].astype(float).reshape(-1)
    return erp_wave

erp = cargar_erp_template_1canal(FILE_ERP, ch_idx)

df = pd.read_excel(FILE_PROMEDIOS)

resultados = []

for columna in df.columns:
    promedio = df[columna].dropna().values.astype(float)

    if len(promedio) != len(erp):
        raise ValueError(
            f"La columna {columna} tiene {len(promedio)} muestras, "
            f"pero el ERP tiene {len(erp)}."
        )

    corr = np.corrcoef(promedio, erp)[0, 1]

    resultados.append({
        "Promedio": columna,
        "Correlacion_con_ERP": corr
    })

df_resultados = pd.DataFrame(resultados)

print(df_resultados)

#df_resultados.to_excel("Correlaciones_ERP.xlsx", index=False)

OUTPUT_DIR = "10_Rdos_alineacion_UnPunto"
os.makedirs(OUTPUT_DIR, exist_ok=True)

output_file = os.path.join(OUTPUT_DIR, "Correlaciones_ERP.xlsx")

df_resultados.to_excel(output_file, index=False)





" guardado del ERP del archivo .mat en un csv"

# %%
import os
import numpy as np
import pandas as pd
import scipy.io

# =========================================================
# PARÁMETROS
# =========================================================

FILE_ERP = 'data_pseudoreal/ERPTemplate.mat'

OUTPUT_DIR = '6_Rdos_Señal_PseudoReal_1'
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'ERPTemplate_Cz.csv')

# Canal
ch_names_all = ['Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz']
canal_objetivo = 'Cz'
ch_idx = ch_names_all.index(canal_objetivo)

# =========================================================
# FUNCIÓN PARA CARGAR ERP
# =========================================================

def cargar_erp_template_1canal(file_erp, ch_idx):

    mat = scipy.io.loadmat(file_erp)
    routput = mat['routput']

    erptemplate1 = routput[0][7][0][1][0][0][0][7]

    # Downsample 256 -> 250
    erptemplate1 = np.delete(erptemplate1, range(0, 256, 43), 0)

    erp_wave = erptemplate1[:, ch_idx].astype(float).reshape(-1)

    return erp_wave

# =========================================================
# CARGAR ERP
# =========================================================

erp_wave = cargar_erp_template_1canal(FILE_ERP, ch_idx)

# =========================================================
# GUARDAR CSV
# =========================================================

df_erp = pd.DataFrame({
    'ERP': erp_wave
})

df_erp.to_csv(OUTPUT_FILE, index=False)

print(f'Archivo guardado en: {OUTPUT_FILE}')
# %%
