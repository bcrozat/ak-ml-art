from ultralytics import YOLO
import torch

def check_cuda():
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")

def train():
    # load model
    model = YOLO("models/yolo11m.pt")  # load a pretrained model (recommended for training)
    # model = YOLO("yolon11.yaml")  # build a new model from YAML
    # model = YOLO("yolo11n.yaml").load("yolo11n.pt")  # build from YAML and transfer weights

    # train model
    results = model.train(data="datasets/Bubbles.v1i.yolov11/data.yaml", device="cuda", epochs=30, imgsz=640)
    # results = model.train(data="<yourdatasetfolder/data.yaml>", epochs=100, imgsz=640)

if __name__ == "__main__":
    check_cuda()
    train()