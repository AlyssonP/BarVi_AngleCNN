from ultralytics import YOLO
import numpy as np
import time

class YoloV8Detect:
    def __init__(self, path_model, width=1920, height=1080, conf=0.5, device='cpu', preLoad=False):
        self.model = YOLO(path_model)
        self.confModel = conf
        self.width = width
        self.height = height
        self.device = device
        
        if(preLoad):
            self.preload_model()

    def preload_model(self):
        print("Pré-carregando o modelo YoloV8...")
        
        dummyFrame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        startTime = time.time()
        self.model(dummyFrame, verbose=False, conf=self.confModel)
        endTime = time.time()
        
        print(f"Modelo YoloV8 pré-carregado em {endTime - startTime:.2f} segundos.")
        print("Pronto para processar o stream de vídeo.")

    def detect(self, img):
        return self.model(img, verbose=False, conf=self.confModel, device=self.device)