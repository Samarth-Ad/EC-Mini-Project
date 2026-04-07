import tensorflow as tf
import numpy as np
import time

# Load model
interpreter = tf.lite.Interpreter(model_path=r"C:\\Users\\Samarth_Ad\\Documents\\PlatformIO\\Projects\\EC-Mini-Project\\src\\models\\model_int8.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_scale, input_zero_point = input_details[0]['quantization']
output_scale, output_zero_point = output_details[0]['quantization']

labels = ["SAFE", "WARNING", "CRITICAL"]

def get_temperature():
    return 30 + np.random.rand() * 20  # 30–50°C

def get_vibration():
    return np.random.rand()  # 0–1

def run_inference():
    # Create sequence (40 timesteps × 2 features)
    sequence = []

    for _ in range(40):
        temp = get_temperature()
        vib = get_vibration()
        sequence.append([temp, vib])

    sequence = np.array(sequence, dtype=np.float32)
    sequence = np.expand_dims(sequence, axis=0)

    # Quantize
    input_data = (sequence / input_scale + input_zero_point).astype(np.int8)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    output = (output - output_zero_point) * output_scale

    prediction = labels[np.argmax(output)]
    return prediction, sequence[0, -1]

# Simulated microcontroller loop
print("[BOOT] System Initialized")

while True:
    prediction, last_values = run_inference()

    print(f"[Sensor] Temp: {last_values[0]:.2f} | Vib: {last_values[1]:.2f}")
    print(f"[Result] {prediction}")
    print("------------------------")

    time.sleep(1)