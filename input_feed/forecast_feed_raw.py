import serial
import time
import numpy as np
import pandas as pd

scaler_mean = 1.08628080
scaler_scale = 1.09102497

def inverse_transform(x):
    return x * scaler_scale + scaler_mean

ser = serial.Serial('COM7', 115200, timeout=1)
time.sleep(2)  # allow MCU to reset

X_test_raw = np.load('X_test_raw.npy') # shape (n, 7)
X_test_dates = np.load('X_test_dates.npy')
y_test = np.load('y_test.npy')

count = 0
y_idx = 0
timing = True

date_strings = np.datetime_as_string(X_test_dates, unit='m')
date_strings = np.char.replace(date_strings, 'T', '')       # '2010-04-1817:55'
date_strings = np.char.replace(date_strings, ':', '')       # '2010-04-181755'
date_strings = np.char.replace(date_strings, '-', '')

for i in range(len(X_test_raw)):
    payload = X_test_raw[i]

    payload_str = ','.join(f'{v:.6f}' for v in payload) + ',' + date_strings[i + 1] + '\n'
    
    ser.write(payload_str.encode('utf-8'))
    
    line = ser.readline().decode().strip()
    if not line:
        continue
    try:
        output = float(line)
        print(f"Output {output:.3f}, expected {inverse_transform(y_test[y_idx]):.3f}")
        y_idx += 1
        if timing:
            line2 = ser.readline().decode().strip()
            print(line2)
    except:
        # print("DEBUG (ignored):", line)
        print(f"From MCU: {line}")
    
    count += 1
    if count >= 30:
        time.sleep(1)  # simulate real readings
    else:
        time.sleep(0.1)