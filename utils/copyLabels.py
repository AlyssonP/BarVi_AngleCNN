import os
import shutil

# modifique para os seus
images_dir = "datasets/dataset_anglePredictor/images_angleDetection"
labels_source_dir = "BarBeR_Dataset/dataset/labels"
labels_target_dir = "datasets/dataset_anglePredictor/labels"

os.makedirs(labels_target_dir, exist_ok=True)

image_names = {os.path.splitext(f)[0] for f in os.listdir(images_dir)
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))}

copiados = 0

for label_file in os.listdir(labels_source_dir):
    if not label_file.endswith(".txt"):
        continue

    label_name = os.path.splitext(label_file)[0]

    if label_name in image_names:
        src = os.path.join(labels_source_dir, label_file)
        dst = os.path.join(labels_target_dir, label_file)
        shutil.copyfile(src, dst)
        copiados += 1

print(f"Total de labels copiados: {copiados}")
