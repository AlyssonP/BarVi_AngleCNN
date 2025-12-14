import os

# modifique para os seus caminhos
images_dir = "datasets/dataset_anglePredictor/images_angleDetection/"
labels_target_dir = "datasets/dataset_anglePredictor/labels"
dataset_dir = "datasets/dataset_anglePredictor/"

os.makedirs(labels_target_dir, exist_ok=True)

paths_imgs = [os.path.abspath(os.path.join(images_dir, f)) for f in os.listdir(images_dir)
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

with open(str(dataset_dir+"imgs.txt"), "w") as file:
    for line in paths_imgs:
        file.write(line+"\n")

print(f"Total de imagens registrados: {len(paths_imgs)}")
