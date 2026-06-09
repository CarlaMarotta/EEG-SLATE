'''
AJUSTE DISTRIBUCIÓN NORMAL, GAMMA, LAPLACE, T DE STUDENT Y G0

El objetivo es ver cuál de las tres distribuciones ajusta mejor a los datos
Se hace el análisis a partir de los segmentos generados con otros script.

Calcula también las siguientes medidas para definir cuál de las tres ajusta mejor:
AIC = Akaike Information Criterion
BIC = Bayesian Information Criterion

Se puede modificar el path a los segmentos que se quiere analizar.



'''
#LIBRERÍAS
# %%
import mne
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, gamma, laplace, t
from scipy.optimize import minimize


#FUNCIONES
# %%
def graficar_distribuciones_segmentos4(segmentos, cantidad):
    
    
    def neg_log_likelihood_g0(params, data, L=1):
        alpha, gamma_param = params
        if alpha >= 0 or gamma_param <= 0:
            return np.inf
        n = L
        z = data
        try:
            from scipy.special import gamma as gamma_func
            term1 = 2 * n**n * gamma_func(n - alpha) * z**(2 * n - 1)
            term2 = (gamma_param ** alpha) * gamma_func(-alpha) * gamma_func(n)
            term3 = (gamma_param + z**2 * n) ** (n - alpha)
            ratio = term1 / (term2 * term3)
            if np.any(ratio <= 0) or np.any(np.isnan(ratio)) or np.any(np.isinf(ratio)):
                return np.inf
            likelihood = np.log(ratio)
            return -np.sum(likelihood)
        except Exception:
            return np.inf

    print("Parámetros estimados para distribución Normal, Gamma, Laplace y G0:")
    mejores_modelos = []
    mejores_bic = []

    for i in range(min(cantidad, len(segmentos))):
        segmento_original = segmentos[i]

        # Normalización a [0,1]
        segmento = (segmento_original - np.min(segmento_original)) / (
            np.max(segmento_original) - np.min(segmento_original) + 1e-8
        )
        segmento = segmento + 1e-8
        
        plt.figure(figsize=(10, 3))
        plt.hist(segmento, bins=50, density=True, alpha=0.6,
                 color='steelblue', label='Histograma')

        x = np.linspace(np.min(segmento), np.max(segmento), 200)

        # --- Normal ---
        mu, std = norm.fit(segmento)
        normal_pdf = norm.pdf(x, mu, std)
        plt.plot(x, normal_pdf, 'k', linewidth=2, label='Normal ajustada')

        # --- Gamma ---
        shape_gamma, loc_gamma, scale_gamma = gamma.fit(segmento)
        gamma_pdf = gamma.pdf(x, shape_gamma, loc=loc_gamma, scale=scale_gamma)
        plt.plot(x, gamma_pdf, 'r--', linewidth=2, label='Gamma ajustada')

        # --- Laplace ---
        loc_lap, scale_lap = laplace.fit(segmento)
        laplace_pdf = laplace.pdf(x, loc=loc_lap, scale=scale_lap)
        plt.plot(x, laplace_pdf, 'm:', linewidth=2, label='Laplace ajustada')
        
        # --- Student-t ---
        df_t, loc_t, scale_t = t.fit(segmento)
        t_pdf = t.pdf(x, df_t, loc=loc_t, scale=scale_t)
        plt.plot(x, t_pdf, 'c--', linewidth=2, label='t-Student ajustada')
        
        # --- G0 ---
        res = minimize(
            neg_log_likelihood_g0,
            [-2.0, 1.0],
            args=(segmento, 1),
            method='Nelder-Mead'
        )

        if res.success:
            alpha_g0, gamma_g0 = res.x
            if gamma_g0 > 0 and not np.isnan(gamma_g0):
                from scipy.special import gamma as gamma_func
                n = 1
                term1 = 2 * n**n * gamma_func(n - alpha_g0) * x**(2 * n - 1)
                term2 = gamma_g0**alpha_g0 * gamma_func(-alpha_g0) * gamma_func(n)
                term3 = (gamma_g0 + n * x**2)**(n - alpha_g0)
                g0_pdf = term1 / (term2 * term3)
                g0_pdf = np.where(np.isfinite(g0_pdf), g0_pdf, 0)
                plt.plot(x, g0_pdf, 'g-.', linewidth=2, label='G0 ajustada')
        else:
            alpha_g0, gamma_g0 = np.nan, np.nan

        # --- Log-likelihoods ---
        loglik_normal = np.sum(np.log(norm.pdf(segmento, mu, std)))
        loglik_gamma  = np.sum(np.log(gamma.pdf(segmento, shape_gamma, loc=loc_gamma, scale=scale_gamma)))
        loglik_laplace = np.sum(np.log(laplace.pdf(segmento, loc=loc_lap, scale=scale_lap)))
        loglik_t = np.sum(np.log(t.pdf(segmento, df_t, loc=loc_t, scale=scale_t)))
        loglik_g0 = -neg_log_likelihood_g0([alpha_g0, gamma_g0], segmento) if not np.isnan(alpha_g0) else np.nan

        # --- AIC / BIC ---
        n_params = {"normal": 2, "gamma": 3, "laplace": 2, "t": 3, "g0": 2}
        n_obs = len(segmento)

        def aic(loglik, k): return 2 * k - 2 * loglik
        def bic(loglik, k): return np.log(n_obs) * k - 2 * loglik

        print(f"Segmento {i+1}:")
        print(f"  Normal  -> mu = {mu:.6f}, sigma = {std:.6f}, loglik = {loglik_normal:.2f}, AIC = {aic(loglik_normal, n_params['normal']):.2f}, BIC = {bic(loglik_normal, n_params['normal']):.2f}")
        print(f"  Gamma   -> shape = {shape_gamma:.4f}, loc = {loc_gamma:.6f}, scale = {scale_gamma:.6f}, loglik = {loglik_gamma:.2f}, AIC = {aic(loglik_gamma, n_params['gamma']):.2f}, BIC = {bic(loglik_gamma, n_params['gamma']):.2f}")
        print(f"  Laplace -> loc = {loc_lap:.6f}, scale = {scale_lap:.6f}, loglik = {loglik_laplace:.2f}, AIC = {aic(loglik_laplace, n_params['laplace']):.2f}, BIC = {bic(loglik_laplace, n_params['laplace']):.2f}")
        print(f"  t-Stud  -> df = {df_t:.3f}, loc = {loc_t:.6f}, scale = {scale_t:.6f}, "
      f"loglik = {loglik_t:.2f}, AIC = {aic(loglik_t, n_params['t']):.2f}, "
      f"BIC = {bic(loglik_t, n_params['t']):.2f}")

        if not np.isnan(loglik_g0):
            print(f"  G0      -> alpha = {alpha_g0:.4f}, gamma = {gamma_g0:.6f}, loglik = {loglik_g0:.2f}, AIC = {aic(loglik_g0, n_params['g0']):.2f}, BIC = {bic(loglik_g0, n_params['g0']):.2f}")
        else:
            print(f"  G0      -> ajuste fallido")
            loglik_g0 = np.nan

        aics = {
            "Normal":  aic(loglik_normal, n_params["normal"]),
            "Gamma":   aic(loglik_gamma, n_params["gamma"]),
            "Laplace": aic(loglik_laplace, n_params["laplace"]),
            "G0":      aic(loglik_g0, n_params["g0"]) if not np.isnan(loglik_g0) else np.inf
        }
        bics = {
            "Normal":  bic(loglik_normal, n_params["normal"]),
            "Gamma":   bic(loglik_gamma, n_params["gamma"]),
            "Laplace": bic(loglik_laplace, n_params["laplace"]),
            "G0":      bic(loglik_g0, n_params["g0"]) if not np.isnan(loglik_g0) else np.inf
        }
        
        aics["t-Student"] = aic(loglik_t, n_params["t"])
        bics["t-Student"] = bic(loglik_t, n_params["t"])

        
        mejor_aic = min(aics, key=aics.get)
        mejor_bic = min(bics, key=bics.get)
        mejores_modelos.append(mejor_aic)
        mejores_bic.append(mejor_bic)

        print(f"  ➤ Mejor modelo según AIC: {mejor_aic}")
        print(f"  ➤ Mejor modelo según BIC: {mejor_bic}")

        plt.title(f'Distribución del segmento {i+1}')
        plt.xlabel('Amplitud')
        plt.ylabel('Densidad')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()



# %%
# Levantar los primeros "n" archivos de segmentos guardados
segmentos_cargados = []
cantidad = 11

for i in range(1, cantidad):
    archivo = f"1_Rdos_Segmentos/segmento_test_08/segment_{i}.csv"
    segmento = np.loadtxt(archivo, delimiter=",")
    segmentos_cargados.append(segmento)

graficar_distribuciones_segmentos4(segmentos_cargados, cantidad)
# %%



