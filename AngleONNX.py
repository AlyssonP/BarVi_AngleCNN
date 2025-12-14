import onnxruntime as ort
import numpy as np
import cv2

class AngleONNX:
    def __init__(self, onnx_path, img_size=128):
        self.img_size = img_size
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, img_gray):
        resized = cv2.resize(img_gray, (self.img_size, self.img_size))
        blob = resized.astype(np.float32) / 255.0
        blob = blob.reshape(1, 1, self.img_size, self.img_size)

        out = self.session.run(None, {self.input_name: blob})[0][0]

        sin_a, cos_a = float(out[0]), float(out[1])
        return np.degrees(np.arctan2(sin_a, cos_a)) % 360
