from AngleONNX import AngleONNX
from utils.YoloV8Detect import YoloV8Detect
from pyzbar.pyzbar import decode

import cv2, time, os, json

def add_padding(img, percent=0.20):
    h, w = img.shape[:2]
    pad_h = int(h * percent)
    pad_w = int(w * percent)
    return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w,
                              cv2.BORDER_CONSTANT, value=[255,255,255])

def rotate_image(frame, angle):
    h, w = frame.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(frame, matrix, (w, h))
    return rotated

def try_zbar(img):
    result = decode(img)
    if len(result) > 0:
        return result[0].data.decode('utf-8')
    return None

def detect_read(image_path, detectionModel:YoloV8Detect, identifier="img02"):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    timeStart = time.time()
    results = detectionModel.detect(img_rgb)
    timeEnd = time.time()
    timeProcessDetect = (timeEnd-timeStart)*1000

    isDecod = False
    isDetect = False

    resultsDetect = list()

    res00 = {
            "IDENTIFIER":identifier,
            "TIME_PROCESS_DETECT_MS":round(timeProcessDetect,2),
            "TIME_PROCESS_DECODE_MS":0.0,
            "TIME_PROCESS_TOTAL_MS": round(timeProcessDetect,2),
            "DETECT": isDetect, "DECODED":isDecod, "method":0}

    for r in results:
        for box in r.boxes:
            isDetect = True
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            roi_pad = cv2.cvtColor(add_padding(roi, percent=0.30), cv2.COLOR_BGR2GRAY)

            timeStart = time.time()
            zbar_raw = try_zbar(roi_pad)
            timeEnd = time.time()
            timeProcessDecod = (timeEnd-timeStart)*1000

            if zbar_raw:
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{zbar_raw}", (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                
                isDecod = True
            
            timeProcessTotal = timeProcessDetect + timeProcessDecod
            res = {
                "IDENTIFIER":identifier,
                "TIME_PROCESS_DETECT_MS":round(timeProcessDetect,2),
                "TIME_PROCESS_DECODE_MS":round(timeProcessDecod,2),
                "TIME_PROCESS_TOTAL_MS": round(timeProcessTotal,2),
                "DETECT": isDetect, "DECODED":isDecod, "method":0}
            resultsDetect.append(res)
            print(res)
    
    if(len(resultsDetect) == 0):
        resultsDetect.append(res00)

    return (resultsDetect, img)

def detect_and_predict_angle(image_path, detectionModel:YoloV8Detect, identifier="img01"):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    timeStart = time.time()
    results = detectionModel.detect(img_rgb)
    timeEnd = time.time()
    timeProcessDetect = (timeEnd-timeStart)*1000

    isDecod = False
    isDetect = False

    resultsDetect = list()

    res00 = {
            "IDENTIFIER":identifier,"TIME_PROCESS_DETECT_MS":round(timeProcessDetect,2),
            "TIME_PROCESS_PREDICT_ANGLE_MS": 0.0, 
            "TIME_PROCESS_DECODE_MS":0.0,
            "TIME_PROCESS_TOTAL_MS": round(timeProcessDetect,2),
            "DETECT": isDetect, "DECODED":isDecod, "method":1}

    for r in results:
        for box in r.boxes:
            isDetect = True
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            roi_pad = cv2.cvtColor(add_padding(roi, percent=0.30), cv2.COLOR_BGR2GRAY)

            timeStart = time.time()
            zbar_raw = try_zbar(roi_pad)
            if zbar_raw:
                isDecod = True
                timeEnd = time.time()
                timeProcessDecod = (timeEnd-timeStart)*1000
                timeProcessTotal = timeProcessDetect + timeProcessDecod
                res = {
                    "IDENTIFIER":identifier,"TIME_PROCESS_DETECT_MS":round(timeProcessDetect,2),
                    "TIME_PROCESS_PREDICT_ANGLE_MS": 0.0, 
                    "TIME_PROCESS_DECODE_MS":round(timeProcessDecod,2),
                    "TIME_PROCESS_TOTAL_MS": round(timeProcessTotal,2),
                    "DETECT": isDetect, "DECODED":isDecod, "method":1}
                resultsDetect.append(res)
                print(res)
                continue
            
            timeStart = time.time()
            angle = angle_predictor.predict(roi_pad)
            timeEnd = time.time()
            timeProcessPredictAgle = (timeEnd-timeStart)*1000

            roi_rot = rotate_image(roi_pad, -angle)

            timeStart = time.time()
            zbar_rot = try_zbar(roi_rot)
            timeEnd = time.time()
            timeProcessDecod = (timeEnd-timeStart)*1000

            if zbar_rot:
                isDecod = True
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{angle:.1f}°", (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            
            timeProcessTotal = timeProcessDetect + timeProcessPredictAgle + timeProcessDecod
            res = {
                "IDENTIFIER":identifier,"TIME_PROCESS_DETECT_MS":round(timeProcessDetect,2),
                "TIME_PROCESS_PREDICT_ANGLE_MS":round(timeProcessPredictAgle,2),
                "TIME_PROCESS_DECODE_MS":round(timeProcessDecod,2),
                "TIME_PROCESS_TOTAL_MS": round(timeProcessTotal,2),
                "DETECT": isDetect, "DECODED":isDecod, "method":1}
            resultsDetect.append(res)
            print(res)

    if(len(resultsDetect) == 0):
        resultsDetect.append(res00)

    return (resultsDetect, img)

print("Carregando YOLOv8n...")
modelDetector = YoloV8Detect("models/yolon_320_0.pt")

print("Carregando modelo ANGLE ONNX...")
angle_predictor = AngleONNX("models/anglecnn_model_100.onnx", img_size=128)

pathDatasetTest = "./BarBeR_Dataset/dataset/test.txt"

pathResultMethod00 = "method00.json"
pathResultMethod01 = "method01.json"

with open(pathDatasetTest, "r") as fileTest:
    resultsMethod00 = list()
    resultsMethod01 = list()
    for pathImg in fileTest.readlines():
        pathImg = pathImg.replace("\n","")
        nome = os.path.basename(pathImg)
        img = cv2.imread(pathImg)

        h, w = img.shape[:2]
        modelDetector.height = h
        modelDetector.width= w
        modelDetector.preload_model()

        (outDetectRead, _) = detect_read(pathImg, modelDetector, identifier=nome)
        (outDetectPredictAngle, _) = detect_and_predict_angle(pathImg, modelDetector, identifier=nome)
        resultsMethod00.extend(outDetectRead)
        resultsMethod01.extend(outDetectPredictAngle)
    
    with open(pathResultMethod00, "w", encoding="utf-8") as f:
        json.dump(resultsMethod00, f, indent=4, ensure_ascii=False)
    
    with open(pathResultMethod01, "w", encoding="utf-8") as f:
        json.dump(resultsMethod01, f, indent=4, ensure_ascii=False)
    
