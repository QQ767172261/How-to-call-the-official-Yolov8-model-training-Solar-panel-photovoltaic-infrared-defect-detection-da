如何调用官方Yolov8模型训练 太阳能电池板光伏红外缺陷检测数据集 通过训练的光伏红外缺陷检测数据集的权重 推理识别 红外缺陷中的['热点', 'PID效应', '阴影', '串联故障
@[toc]


光伏巡检太阳能电池板航拍红外缺陷目标检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5d295dde4ac249e7a859665f7e961a5b.png)

2274  张    4类   
names: ['Hotspot', 'PID', 'Shadow', 'String']
名称：['热点', 'PID效应', '阴影', '串联故障']
8:1:1比例划分
train：1819张，val：227张，test：228张
标注文件为YOLO适用的txt格式。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8fd9c723cb4046a28d0d49d654c6b817.png)

# 基于YOLOv8的光伏巡检太阳能电池板红外缺陷检测系统开发：从数据预处理到模型部署全流程实战

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b2b6cc38718449f1b02316d5ce2c6ec6.png)


## 📌 一、项目背景与目标

本项目旨在使用 **YOLOv8** 深度学习框架，基于航拍红外图像对太阳能电池板进行缺陷检测，包括四类常见故障：

| 类别编号 | 标签名称   | 中文解释       |
|----------|------------|----------------|
| 0        | `Hotspot`  | 热点效应       |
| 1        | `PID`      | 电势诱导衰减（Potential Induced Degradation） |
| 2        | `Shadow`   | 阴影遮挡       |
| 3        | `String`   | 串联电路故障   |

该数据集共 **2274 张图像**，已按 **8:1:1** 划分为训练集、验证集和测试集，并提供 YOLO 兼容的 `.txt` 格式标注文件。

---

## 🧱 二、数据准备与预处理

### ✅ 数据集目录结构要求

确保你的数据集组织如下：

```
solar_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每张图像对应一个 `.txt` 文件，格式为：

```
class_id x_center y_center width height
```

---

## 📄 三、创建 `data.yaml` 文件

在项目根目录下创建 `solar_data.yaml`：

```yaml
# solar_data.yaml

train: ./solar_dataset/images/train
val: ./solar_dataset/images/val
test: ./solar_dataset/images/test

nc: 4  # 类别数量
names: ['Hotspot', 'PID', 'Shadow', 'String']
```

---

## 🛠️ 四、环境搭建

安装必要的依赖库：

```bash
pip install ultralytics opencv-python matplotlib
```

---

## 🚀 五、YOLOv8 模型训练

### 🧠 使用 YOLOv8m 进行训练（适合中等规模数据集）

```python
from ultralytics import YOLO

# 加载预训练YOLOv8模型（可选 yolov8n / s / m / l / x）
model = YOLO('yolov8m.pt')

# 开始训练
results = model.train(
    data='solar_data.yaml',
    epochs=150,                 # 训练轮数
    imgsz=640,                  # 图像尺寸
    batch=16,                   # 批大小（根据GPU显存调整）
    name='solar_yolo_train',   # 输出目录名
    project='solar_detector'   # 项目文件夹名
)
```

> 💡 提示：
> - 如果没有 GPU，可以加参数 `device='cpu'`
> - 可视化训练过程：`plots=True`
> - 更多参数请参考 [YOLOv8 文档](https://docs.ultralytics.com/modes/train/)

---

## 🔍 六、推理测试一张图片

训练完成后，可以用最佳权重对单张图片进行预测：

```python
# 加载最佳权重
model = YOLO('runs/detect/solar_yolo_train/weights/best.pt')

# 对单张图片进行推理
results = model.predict(source='solar_dataset/images/val/your_image.jpg', show=True, conf=0.25)

for result in results:
    boxes = result.boxes
    print(boxes)  # 打印检测框信息
```

---

## 🎥 七、实时视频流或摄像头检测

适用于无人机巡检实时监测场景：

```python
import cv2

# 使用摄像头或视频文件
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow('Solar Panel Defect Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 📊 八、性能评估（验证集）

使用以下命令对验证集进行评估：

```bash
yolo task=detect mode=val model=runs/detect/solar_yolo_train/weights/best.pt data=solar_data.yaml
```

输出指标包括：

- mAP@0.5
- Precision / Recall
- F1-score
- Box loss 和 Object loss

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bb249adf48854fc9b99a6a7d01679bf9.png)


## 📦 九、模型导出为 ONNX / TensorRT / TFLite 等格式

便于边缘设备部署：

```bash
yolo export model=runs/detect/solar_yolo_train/weights/best.pt format=onnx
```

支持的格式有：

| 格式 | 命令 |
|------|------|
| ONNX | `format=onnx` |
| TensorRT | `format=engine` |
| TensorFlow SavedModel | `format=saved_model` |
| TFLite | `format=tflite` |
| CoreML | `format=coreml` |

---

## 📁 十、训练结果保存路径说明

训练完成后，YOLO 会自动将以下内容保存在 `runs/detect/solar_yolo_train/` 目录中：

```
runs/detect/solar_yolo_train/
├── weights/
│   ├── best.pt       # 最佳权重
│   └── last.pt       # 最后一次 epoch 的权重
├── results.csv       # 每轮的指标记录
├── results.png       # 指标曲线图
└── train_batch*.jpg  # 训练时增强后的样本图像
```

---


### 📦 示例：Flask Web API 构建光伏缺陷检测服务

#### 1. 安装 Flask

```bash
pip install flask flask-cors
```

#### 2. 创建 `app.py`

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from io import BytesIO
from PIL import Image

app = Flask(__name__)
model = YOLO('runs/detect/solar_yolo_train/weights/best.pt')

def read_image(file):
    img = Image.open(BytesIO(file.read()))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

@app.route('/detect', methods=['POST'])
def detect_defects():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    img = read_image(file)
    
    results = model(img)
    detections = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]
            detections.append({
                "label": label,
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence
            })

    return jsonify(detections)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
```

#### 3. 启动服务

```bash
python app.py
```

#### 4. 发送请求（使用 Postman 或 Python 脚本）

```python
import requests

url = "http://localhost:5000/detect"
with open("path_to_your_image.jpg", "rb") as f:
    files = {'image': f}
    response = requests.post(url, files=files)

print(response.json())
```

---


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/770d57ad12544a7e996edda2d00ae9e8.png)


---


