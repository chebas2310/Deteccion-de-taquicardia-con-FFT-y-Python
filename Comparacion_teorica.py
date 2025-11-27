import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from numpy.fft import rfft, rfftfreq

# ============================
# 1. Cargar señal y parámetros
# ============================

sig = np.load("208_proc_19_27.npy")   # tu señal ECG filtrada y normalizada
fs = 360
N = len(sig)
t = np.arange(N) / fs

# Usamos ventana Hann (igual que el preprocesamiento)
window = np.hanning(N)

# ============================
# 2. FFT numérica
# ============================
Y = rfft(sig * window)
freqs = rfftfreq(N, 1/fs)
mag_fft = np.abs(Y) / N   # magnitud normalizada tipo "amplitud espectral real"

# ============================
# 3. Cargar tus K componentes teóricos
# ============================
# Debe tener columnas: k_index, frequency_Hz, amplitude, phase_rad
df = pd.read_csv("208_fft_model_components_K30.csv")

# Valores teóricos extraídos del modelo
f_theo = df["frequency_Hz"].values
A_theo = df["amplitude"].values   # amplitud A_i
phi_theo = df["phase_rad"].values

# ============================
# 4. Transformada teórica (convención que tú usaste)
# ============================
# X(f) = (A_i/2)*e^{j phi_i} δ(f - f_i)
# Para graficar: solo representamos |A_i/2| mediante una línea vertical
A_impulses = A_theo / 2    # porque tu convención usa A_i/2

# ============================
# 5. Gráfica comparativa
# ============================

plt.figure(figsize=(12, 6))

# FFT numérica
plt.plot(freqs, mag_fft, label="FFT Numérica (Python)", alpha=0.75)

# Impulsos teóricos
for f, amp in zip(f_theo, A_impulses):
    plt.vlines(f, 0, amp, colors="red", linestyles="dashed", linewidth=2)

plt.title("Comparación entre FFT Numérica y Transformada Teórica\n(con convención X(f) usando A_i/2)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 60)
plt.grid(True, alpha=0.3)
plt.legend(["FFT numérica", "Transformada teórica (A_i/2)"], loc="upper right")
plt.tight_layout()
plt.show()
