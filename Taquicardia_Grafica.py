import wfdb
import matplotlib.pyplot as plt
import numpy as np

# Configuración
record_name = "208"
inicio_segundos = 19
fin_segundos = 27


# Cargar registros
record = wfdb.rdrecord(record_name)
annotations = wfdb.rdann(record_name, 'atr')

fs = record.fs
inicio_muestras = int(inicio_segundos * fs)
fin_muestras = int(fin_segundos * fs)

# Asegurar límites
fin_muestras = min(fin_muestras, len(record.p_signal))

# Segmento
senal_segmento = record.p_signal[inicio_muestras:fin_muestras, 0]
tiempo_segmento = np.arange(inicio_muestras, fin_muestras) / fs

# Anotaciones dentro del segmento
annotaciones_en_segmento = [
    (sample, symbol) 
    for sample, symbol in zip(annotations.sample, annotations.symbol)
    if inicio_muestras <= sample < fin_muestras
]

# Gráfica
plt.figure(figsize=(15, 6))
plt.plot(tiempo_segmento, senal_segmento, linewidth=1.2)
plt.title(f'ECG - Segmento {inicio_segundos}s a {fin_segundos}s - {record_name}')
plt.xlabel('Tiempo (segundos)')
plt.ylabel('Amplitud (mV)')
plt.grid(True, alpha=0.3)

# Marcar anotaciones
for sample, symbol in annotaciones_en_segmento:
    t = sample / fs
    idx = sample - inicio_muestras
    amp = senal_segmento[idx]
    plt.plot(t, amp, 'ro', markersize=7)
    plt.text(t, amp + 0.1, symbol,
             fontsize=12, ha='center', va='bottom',
             bbox=dict(boxstyle="round,pad=0.2", facecolor="red", alpha=0.6))

plt.tight_layout()
plt.show()
