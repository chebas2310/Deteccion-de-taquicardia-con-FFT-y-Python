# ==============================
#   ETAPA 4: PROCESAMIENTO ECG
#        Segmento 19-27s
#        Registro 208 MIT-BIH
# ==============================

import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy.signal.windows import hann


# -----------------------------
# 1. CONFIGURACIÓN
# -----------------------------
record_name = "208"
canal = 0
inicio_seg = 19
fin_seg = 27
fs_notch = 50   # frecuencia de red

# -----------------------------
# 2. CARGAR ECG Y EXTRAER SEGMENTO
# -----------------------------
record = wfdb.rdrecord(record_name)
fs = record.fs

# Segmento en muestras
i0 = int(inicio_seg * fs)
i1 = int(fin_seg * fs)

signal_raw = record.p_signal[i0:i1, canal]
t = np.arange(i0, i1) / fs

print(f"Frecuencia de muestreo: {fs} Hz")
print(f"Duración del segmento: {len(signal_raw)/fs:.2f} s")

# -----------------------------
# 3. FILTRO PASA–BANDA (0.5–40 Hz)
# -----------------------------
lowcut = 0.5
highcut = 40.0

def butter_bandpass(low, high, fs, order=3):
    nyq = fs * 0.5
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

b, a = butter_bandpass(lowcut, highcut, fs, 3)
signal_bp = filtfilt(b, a, signal_raw)

# -----------------------------
# 4. NOTCH 50Hz (ruido de red)
# -----------------------------
w0 = fs_notch / (fs / 2)
b_notch, a_notch = iirnotch(w0, 30)
signal_notch = filtfilt(b_notch, a_notch, signal_bp)

# -----------------------------
# 5. NORMALIZACIÓN (z-score)
# -----------------------------
signal_mean = np.mean(signal_notch)
signal_std = np.std(signal_notch)
signal_norm = (signal_notch - signal_mean) / signal_std

# -----------------------------
# 6. GRAFICAR RAW VS FILTRADA
# -----------------------------
plt.figure(figsize=(15,5))
plt.plot(t, signal_raw, label="Señal sin procesar", alpha=0.6)
plt.plot(t, signal_notch, label="Procesada (0.5–40Hz + Notch)", linewidth=1.2)
plt.plot(t, signal_norm, label="Normalizada", linewidth=1.0)
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (mV)")
plt.title("ECG 208 – Segmento 19–27s – Proceso de Filtrado")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 7. FFT
# -----------------------------
N = len(signal_norm)
window = hann(N)
signal_win = signal_norm * window

Y = np.fft.rfft(signal_win)
freqs = np.fft.rfftfreq(N, 1/fs)
mag = np.abs(Y) / N

plt.figure(figsize=(12,4))
plt.plot(freqs, mag)
plt.xlim(0, 80)
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.title("FFT del ECG Procesado (208, 19–27s)")
plt.grid()
plt.tight_layout()
plt.show()

# -----------------------------
# 8. PSD (WELCH)
# -----------------------------
f_welch, Pxx = welch(signal_norm, fs=fs, nperseg=2*fs)

plt.figure(figsize=(12,4))
plt.semilogy(f_welch, Pxx)
plt.xlim(0, 80)
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Densidad Espectral (PSD)")
plt.title("Densidad Espectral – Welch – ECG Procesado")
plt.grid()
plt.tight_layout()
plt.show()

# -----------------------------
# 9. GUARDAR RESULTADOS
# -----------------------------
#np.save("208_proc_19_27.npy", signal_norm)
#print("✓ Señal procesada guardada como 208_proc_19_27.npy")
