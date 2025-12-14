import os
import cv2
import random

def yolo_to_pixels(box, img_w, img_h):
    x_center, y_center, w, h = box

    x_center *= img_w
    y_center *= img_h
    w *= img_w
    h *= img_h

    x1 = int(x_center - w/2)
    y1 = int(y_center - h/2)
    x2 = int(x_center + w/2)
    y2 = int(y_center + h/2)

    return x1, y1, x2, y2


def rotate_crop(crop, angle):
    h, w = crop.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(crop, M, (w, h), borderValue=(255,255,255))

    return rotated


def cropROI(x1, y1, x2, y2, img):

    img_h, img_w = img.shape[:2]

    w_box = x2 - x1
    h_box = y2 - y1
    side = max(w_box, h_box)

    cx = x1 + w_box / 2
    cy = y1 + h_box / 2

    x1_s = int(cx - side / 2)
    y1_s = int(cy - side / 2)
    x2_s = int(cx + side / 2)
    y2_s = int(cy + side / 2)

    x1_s = max(0, x1_s)
    y1_s = max(0, y1_s)
    x2_s = min(img_w, x2_s)
    y2_s = min(img_h, y2_s)

    crop = img[y1_s:y2_s, x1_s:x2_s]
    return crop


def processYoloDataset(
        txt_path,
        labels_folder,
        output_folder="angle_dataset/",
        n_rotations=6
    ):

    os.makedirs(output_folder, exist_ok=True)

    with open(txt_path, "r") as f:
        imgs = [l.strip() for l in f.readlines()]

    index = 0

    for img_path in imgs:
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_h, img_w = img.shape[:2]

        name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_folder, name + ".txt")

        if not os.path.exists(label_path):
            continue

        with open(label_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            cls, x, y, w, h = map(float, parts)

            x1, y1, x2, y2 = yolo_to_pixels((x, y, w, h), img_w, img_h)

            crop = cropROI(x1, y1, x2, y2, img)
            if crop is None or crop.size == 0:
                continue

            # rotação sintética 90°
            for _ in range(n_rotations):
                angle = random.uniform(0, 90)
                rotated = rotate_crop(crop, angle)
                
                out_name = f"crop_{index:06d}_angle_{int(angle)}.png"
                cv2.imwrite(os.path.join(output_folder, out_name), rotated)
                index += 1

    print(f"[OK] Dataset criado. Total: {index} imagens.")
