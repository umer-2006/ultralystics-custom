import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'E:\models\YOLOv11\largedatesets\ultralytics-main\yolov11m-test.yaml')
    model.train(data=r'E:\models\YOLOv11\largedatesets\ultralytics-main\data.yaml',
                cache=False,
                imgsz=320,
                epochs=100,
                single_cls=False,  # 是否是单类别检测
                batch=16,
                close_mosaic=0,
                workers=10,
                device='0',
                optimizer='SGD',
                amp=True,
                project='runs/train',
                name='exp',
                )