from utils.prepareAngleDatasetFromYolo import processYoloDataset

processYoloDataset(
    txt_path="./datasets/dataset_anglePredictor/imgs.txt",      # Arquivo de caminho das imagens
    labels_folder="./datasets/dataset_anglePredictor/labels/",  # Anotações no padrão para YOLO
    output_folder="./datasets/angleDataset_ok/",                # Caminho do dataset a ser Criado
    n_rotations=6                                               # Quantidade de rotação aleatória de cada imagem
)
