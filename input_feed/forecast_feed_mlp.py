import serial
import time
import numpy as np

scale_in, zero_point_in = (0.07162251, -47)
scale_out, zero_point_out = (0.0186723, -79)

scaler_mean = 1.08628080
scaler_scale = 1.09102497

def quantize_input(x_float):
    x_int8 = np.round(x_float / scale_in + zero_point_in).astype(np.int8)
    return x_int8

def dequantize_output(x_int):
    return scale_out * (x_int - zero_point_out)

def inverse_transform(x):
    return x * scaler_scale + scaler_mean

# Replace with your COM port / USB port for Pico
ser = serial.Serial('COM7', 115200, timeout=1)
time.sleep(2)  # allow MCU to reset

# Load test data
X_test_flat = np.load('X_test_flat.npy')         # shape (num_windows, 186)
y_test = np.load('y_test.npy')

# Then feed one new value at a time
for i in range(len(X_test_flat)):
    payload = X_test_flat[i]
    # print(payload.shape)

    payload_str = ','.join(map(str, quantize_input(payload))) + '\n'
    ser.write(payload_str.encode('utf-8'))
    
    line = ser.readline().decode().strip()
    if not line:
        continue
    try:
        quantized_output = int(line)
        dequant = dequantize_output(quantized_output)   
        descale = inverse_transform(dequant)
        print(f"Output quantized: {quantized_output}, output dequantized: {dequant:.3f}, output rescaled: {descale:.3f} expected {y_test[i]:.3f}")
    except:
        # ignore non-numeric chatter from the Pico
        print("DEBUG (ignored):", line)
    
    time.sleep(1)  # simulate n-second interval
