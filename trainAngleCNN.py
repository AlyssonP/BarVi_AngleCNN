from AngleCNN import AnglePredictor

model = AnglePredictor(img_size=128, lr=1e-3)

model.train(
    dataset_folder="./datasets/angleDataset_ok/",
    epochs=100,
    batch=16
)

model.export_onnx("./models/anglecnn_model_100.onnx")
