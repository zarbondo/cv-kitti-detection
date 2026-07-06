# Детектирование объектов на KITTI

Учебная практика, МТУСИ, кафедра МКиИТ. Сравнение 5 моделей детектирования
объектов дорожной сцены (Car, Pedestrian, Cyclist) на датасете KITTI.

Модели: YOLOv5s, YOLOv8n (ultralytics), Faster R-CNN, SSD300, RetinaNet (torchvision).
Все дообучаются с весов COCO. Метрики: mAP@[.5:.95], mAP@0.5.

## Запуск

```bash
pip install -r requirements.txt
```

Датасет: KITTI 2D object detection (image_2 + label_2), положить в
`data/raw/kitti/training/`. Скачать можно с официального сайта
(cvlibs.net) или с Kaggle (klemenko/kitti-dataset).

```bash
python -m src.dataset.prepare        # подготовка данных
python main.py --model yolov8        # обучение одной модели
python main.py --all                 # все 5 подряд
python -m src.utils.utils            # графики и сравнение
python -m src.utils.visualize --model faster_rcnn   # примеры предсказаний
```

## Структура

- configs/ - конфиг с гиперпараметрами
- src/dataset/ - подготовка данных и Dataset
- src/models/ - модели
- src/training/ - обучение
- src/evaluation/ - метрики
- src/utils/ - графики и визуализация
- notebooks/ - анализ датасета
- results/ - логи, веса, графики
