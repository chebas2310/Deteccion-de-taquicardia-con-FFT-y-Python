import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ajusta el nombre si hace falta
csvfile = "208_fft_model_components_K30.csv"
df = pd.read_csv(csvfile)

# rango fisiológico (Hz)
f_min = 1.0
f_max = 3.5

# 1) Filtrar en rango fisiológico
df_phys = df[(df['frequency_Hz'] >= f_min) & (df['frequency_Hz'] <= f_max)].copy()

if len(df_phys)==0:
    print("No hay componentes en el rango fisiológico 1-3.5 Hz.")
else:
    # 2) Seleccionar el de mayor mag_v dentro del rango
    idx_max = df_phys['mag_v'].idxmax()
    row = df_phys.loc[idx_max]
    f0 = row['frequency_Hz']
    mag0 = row['mag_v']
    bpm0 = f0 * 60
    print(f"Candidata frecuencia fundamental: {f0:.4f} Hz, mag_v={mag0:.1f}, BPM={bpm0:.1f}")

    # listar otros candidatos cercanos en orden de mag_v
    print("\nOtros componentes en rango fisiológico (ordenados por mag_v):")
    display_cols = ['frequency_Hz','mag_v','Amplitud','phase_rad'] if 'Amplitud' in df.columns else ['frequency_Hz','mag_v']
    print(df_phys.sort_values('mag_v', ascending=False)[display_cols].to_string(index=False))

# 3) Si el pico global está fuera del rango, mostrar su info y comprobar si puede ser armónico
idx_global = df['mag_v'].idxmax()
rowg = df.loc[idx_global]
print(f"\nPico global: f={rowg['frequency_Hz']:.4f} Hz, mag_v={rowg['mag_v']:.1f}")

# 4) Graficar espectro y marcar f0 y pico global
plt.figure(figsize=(10,4))
plt.stem(df['frequency_Hz'], df['mag_v'], basefmt=" ", use_line_collection=True)
if len(df_phys)>0:
    plt.axvline(f0, color='green', linestyle='--', label=f'Fundamental candidato {f0:.3f} Hz')
plt.axvline(rowg['frequency_Hz'], color='red', linestyle=':', label=f'Pico global {rowg["frequency_Hz"]:.3f} Hz')
plt.xlim(0, 40)
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('mag_v')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
