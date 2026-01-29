import serial
import time
import numpy as np

scaler_mean = 1.08628080
scaler_scale = 1.09102497

def inverse_transform(x):
    return x * scaler_scale + scaler_mean

# Replace with your COM port / USB port for Pico
ser = serial.Serial('COM7', 115200, timeout=1)
time.sleep(2)  # allow MCU to reset

# Load test data
X_test_flat = np.load('X_test_flat.npy')         # shape (num_windows, 230)
y_test = np.load('y_test.npy')

# Then feed one new value at a time
for i in range(len(X_test_flat)):
    payload = X_test_flat[i]

    payload_str = ','.join(f"{x:.3f}" for x in payload) + '\n'
    ser.write(payload_str.encode('utf-8'))
    
    line = ser.readline().decode().strip()
    if not line:
        continue
    try:
        output = float(line)   
        descale = inverse_transform(output)
        print(f"Output: {output:.3f}, output rescaled: {descale:.3f} expected {y_test[i]:.3f}")
    except:
        # ignore non-numeric chatter from the Pico
        print("DEBUG (ignored):", line)
    
    time.sleep(1)  # simulate n-second interval
