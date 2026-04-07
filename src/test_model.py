import tensorflow as tf
import numpy as np

# Load INT8 model
interpreter = tf.lite.Interpreter(model_path=r"C:\\Users\\Samarth_Ad\\Documents\\PlatformIO\\Projects\\EC-Mini-Project\\src\\models\\model_int8.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Get quantization params
input_scale, input_zero_point = input_details[0]['quantization']
output_scale, output_zero_point = output_details[0]['quantization']

# STEP 1: Create FLOAT input (simulate real sensor)
float_input = np.random.rand(1, 40, 2).astype(np.float32)

# STEP 2: Quantize to INT8
int8_input = (float_input / input_scale + input_zero_point).astype(np.int8)

# STEP 3: Set input
interpreter.set_tensor(input_details[0]['index'], int8_input)

# STEP 4: Run inference
interpreter.invoke()

# STEP 5: Get output
int8_output = interpreter.get_tensor(output_details[0]['index'])

# STEP 6: Dequantize output
float_output = (int8_output - output_zero_point) * output_scale

# STEP 7: Prediction
labels = ["SAFE", "WARNING", "CRITICAL"]
prediction = labels[np.argmax(float_output)]

print("Raw INT8 Output:", int8_output)
print("Dequantized Output:", float_output)
print("Prediction:", prediction)