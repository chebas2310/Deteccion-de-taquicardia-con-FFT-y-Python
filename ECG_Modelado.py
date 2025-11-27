# reconstruccion_fft.py
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import rfft, rfftfreq, irfft
import pandas as pd

# ------------- CONFIGURACION -------------
fs = 360                # frecuencia de muestreo (MIT-BIH)
fnpy = "208_proc_19_27.npy"  # archivo con señal filtrada y normalizada
K = 30                  # numero de componentes a conservar (ajustable)
fmax_plot = 80          # max freq para graficas
save_prefix = "208_fft_model"  # prefijo para archivos guardados
# -----------------------------------------

# 1) cargar señal procesada
sig = np.load(fnpy)            # señal normalizada ya filtrada
N = len(sig)
t = np.arange(N) / fs

print(f"Señal cargada: {fnpy}, N={N}, dur={N/fs:.3f}s, fs={fs}Hz")

# 2) aplicar ventana (Hann) para reducir leakage
window = np.hanning(N)
sig_win = sig * window

# 3) FFT (unilateral para reales)
Y = rfft(sig_win)
freqs = rfftfreq(N, 1/fs)
mag = np.abs(Y)

# 4) seleccionar K componentes más potentes (excluyendo DC opcional)
#    Evitamos seleccionar el índice 0 (DC) salvo que sea relevante
idx_sorted = np.argsort(mag)   # orden ascendente
idx_top = idx_sorted[-K:]      # índices de las K mayores magnitudes

# opcional: excluir DC si aparece en idx_top
if 0 in idx_top:
    idx_top = idx_top[idx_top != 0]
    # si quedó menos que K, rellenamos con siguientes mayores
    extra = K - len(idx_top)
    if extra > 0:
        remaining = [i for i in idx_sorted if i not in idx_top and i != 0]
        idx_top = np.concatenate([idx_top, remaining[-extra:]])

# ordenar idx_top por frecuencia ascendente para presentación
idx_top = np.sort(idx_top)

# 5) construir Y2 con solo las K componentes
Y2 = np.zeros_like(Y)
Y2[idx_top] = Y[idx_top]

# 6) reconstrucción por iFFT (compensando ventana en amplitud)
sig_recon = irfft(Y2, n=N)
# compensar energia perdida por la ventana (aprox.)
comp_factor = np.mean(window)
if comp_factor == 0:
    comp_factor = 1.0
sig_recon = sig_recon / comp_factor

# 7) calcular amplitud, frecuencia y fase para cada componente seleccionada
components = []
for k in idx_top:
    A = 2 * np.abs(Y[k]) / N      # amplitud aproximada (factor 2 por simetría)
    A = A / comp_factor           # compensación ventana
    phi = np.angle(Y[k])          # fase (radianes)
    f = freqs[k]
    components.append((k, f, A, phi, np.abs(Y[k])))

# 8) ordenar componentes por frecuencia y crear DataFrame
df = pd.DataFrame(components, columns=["k_index","frequency_Hz","amplitude","phase_rad","mag_Y"])
df = df.sort_values("frequency_Hz").reset_index(drop=True)

# guardar componentes a CSV
csvname = f"{save_prefix}_components_K{K}.csv"
df.to_csv(csvname, index=False)
print(f"Se guardaron {len(df)} componentes en {csvname}")

# 9) calcular métricas: RMSE y R^2
rmse = np.sqrt(np.mean((sig - sig_recon)**2))
ss_res = np.sum((sig - sig_recon)**2)
ss_tot = np.sum((sig - np.mean(sig))**2)
r2 = 1 - ss_res/ss_tot

print(f"RMSE reconstrucción: {rmse:.6f}")
print(f"R^2 reconstrucción: {r2:.4f}")

# guardar reconstrucción
np.save(f"{save_prefix}_recon_K{K}.npy", sig_recon)
print(f"Reconstrucción guardada en: {save_prefix}_recon_K{K}.npy")

# 10) Graficar: señal original vs reconstruida (tiempo)
plt.figure(figsize=(12,4))
plt.plot(t, sig, label="Señal (procesada)")
plt.plot(t, sig_recon, label=f"Reconstrucción K={K}", alpha=0.8)
plt.xlim(0, min(2, t[-1]))  # mostrar primeros 2 segundos para detalle
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (u.a.)")
plt.title("Señal procesada vs reconstrucción por FFT")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 11) Graficar espectro original y espectro de reconstrucción (magnitud)
Y_orig = rfft(sig * np.hanning(N))
Y_recon = rfft(sig_recon * np.hanning(N))
mag_orig = np.abs(Y_orig) / N
mag_recon = np.abs(Y_recon) / N

plt.figure(figsize=(12,4))
plt.plot(freqs, mag_orig, label="Espectro (original)", alpha=0.8)
plt.plot(freqs, mag_recon, label=f"Espectro (recon K={K})", alpha=0.8)
plt.xlim(0, fmax_plot)
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.title("Comparación de espectros: original vs reconstrucción")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 12) Mostrar tabla resumida en pantalla (top 10 por magnitud)
print("\nTop componentes (por frecuencia):")
print(df.to_string(index=False, max_rows=20))

# 13) Opcional: imprimir en formato de función (suma de cosenos)
print("\nForma aproximada para informe (truncada a K términos):")
print("x_hat(t) = " + " + ".join([f"{row['amplitude']:.4f}*cos(2*pi*{row['frequency_Hz']:.3f}*t + {row['phase_rad']:.3f})" 
                                 for _, row in df.iterrows()]))

# fin del script
