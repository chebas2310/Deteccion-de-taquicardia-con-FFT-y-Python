import wfdb
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# CONFIGURACIÓN
# -----------------------------
record_name = "208"   # ECG con taquicardia ventricular
window_size_sec = 8   # duración del intervalo recomendado
min_beats_for_tachy = 3
tachy_hr_threshold = 100  # taquicardia > 100 lpm
# -----------------------------

# Cargar registro
record = wfdb.rdrecord(record_name)
ann = wfdb.rdann(record_name, 'atr')

fs = record.fs
samples = ann.sample
symbols = ann.symbol
times = samples / fs

# Filtrar solo latidos válidos (N y V)
valid_symbols = ['N', 'V']
beats = [(t, s) for t, s in zip(times, symbols) if s in valid_symbols]

# Convertir a arrays
beat_times = np.array([b[0] for b in beats])
beat_types = np.array([b[1] for b in beats])

# -----------------------------
# FUNCIÓN PARA CALCULAR HR EN UNA VENTANA
# -----------------------------
def heart_rate_in_window(start, end):
    mask = (beat_times >= start) & (beat_times < end)
    window_beats = beat_times[mask]
    if len(window_beats) < 2:
        return None
    rr = np.diff(window_beats)
    hr = 60 / np.mean(rr)
    return hr

# -----------------------------
# BUSCAR INTERVALO NORMAL Y TAQUICARDIA
# -----------------------------
normal_intervals = []
tachy_intervals = []

duration = beat_times[-1]

for start in np.arange(0, duration - window_size_sec, 1):  
    end = start + window_size_sec
    hr = heart_rate_in_window(start, end)

    if hr is None:
        continue

    # tipos dentro de la ventana
    mask = (beat_times >= start) & (beat_times < end)
    window_types = beat_types[mask]

    if len(window_types) == 0:
        continue

    # Condición de ritmo normal
    if all(t == 'N' for t in window_types) and hr < 90:
        normal_intervals.append((start, end, hr))

    # Condición de taquicardia ventricular
    if list(window_types).count('V') >= min_beats_for_tachy and hr > tachy_hr_threshold:
        tachy_intervals.append((start, end, hr))

# -----------------------------
# RESULTADOS
# -----------------------------
print("\n=== Intervalos recomendados ===")

if normal_intervals:
    sn = normal_intervals[0]
    print(f"\nRitmo NORMAL recomendado:")
    print(f"Inicio: {sn[0]:.2f} s  |  Fin: {sn[1]:.2f} s  |  HR ≈ {sn[2]:.1f} bpm")
else:
    print("\nNo se detectó un intervalo normal claro.")

if tachy_intervals:
    st = tachy_intervals[0]
    print(f"\nTAQUICARDIA recomendada:")
    print(f"Inicio: {st[0]:.2f} s  |  Fin: {st[1]:.2f} s  |  HR ≈ {st[2]:.1f} bpm")
else:
    print("\nNo se detectó un intervalo de taquicardia.")

# -----------------------------
# OPCIONAL: GRAFICAR EL PRIMER INTERVALO DE TAQUICARDIA
# -----------------------------
if tachy_intervals:
    t0, t1, _ = tachy_intervals[0]
    i0 = int(t0 * fs)
    i1 = int(t1 * fs)
    sig = record.p_signal[i0:i1, 0]
    t = np.arange(i0, i1) / fs

    plt.figure(figsize=(14,5))
    plt.plot(t, sig)
    plt.title(f"Segmento de taquicardia sugerido ({t0:.1f}s – {t1:.1f}s)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (mV)")
    plt.grid()
    plt.show()

