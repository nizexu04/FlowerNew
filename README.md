# 花识别程序（Flower Recognition）

## 1. 项目亮点
- AI 能力：基于 `PyTorch` 进行图像分类与模型评估
- 工程能力：`FastAPI` 推理服务 + 可视化演示页面
- 交付能力：`Docker` 一键部署 + 可复现文档
- 实习导向：包含可直接写进简历的结果与指标模板

## 2. 项目目标
- 识别常见花卉类别（建议先做 5 类，再扩展到 10+）
- 达到可用准确率（建议测试集 Accuracy >= 85%）
- 提供可调用 API 与可演示页面
- 让面试官能快速理解你的技术深度与工程思维

## 3. 功能范围

## 已实现目标（MVP 设计）
- 上传图片并返回预测类别
- 返回置信度（Top-1 / Top-K）
- 健康检查接口
- 训练与评估脚本

## 进阶目标（可迭代）
- 模型对比实验（MobileNet vs EfficientNet）
- 训练可视化（TensorBoard）
- 在线部署（云服务器/容器平台）
- 简单用户系统与历史记录

## 4. 技术栈
- Python 3.10+
- PyTorch（训练、推理）
- FastAPI + Uvicorn（后端 API）
- Gradio（演示 UI，可替换 React）
- NumPy / Pillow / OpenCV（图像处理）
- Docker / Docker Compose（部署）
- pytest（测试）

## 5. 目录结构
```bash
flower-recognition/
├── app/
│   ├── api.py                 # FastAPI 入口
│   ├── inference.py           # 推理逻辑
│   └── schemas.py             # 请求/响应结构
├── data/
│   ├── raw/                   # 原始数据
│   ├── processed/             # 清洗后数据
│   └── splits/                # train/val/test 划分
├── models/
│   ├── best_model.pth
│   └── class_to_idx.json
├── scripts/
│   ├── prepare_data.py        # 数据清洗与划分
│   ├── train.py               # 训练脚本
│   ├── evaluate.py            # 评估脚本
│   └── export_model.py        # 模型导出（可选）
├── web/
│   └── gradio_app.py          # 演示页面
├── tests/
│   ├── test_api.py
│   └── test_inference.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 6. 接入真实数据集（Oxford Flowers-102）
这个项目已支持直接下载并转换 `Oxford Flowers-102` 为训练脚本可用目录结构。
```bash
bash scripts/run_real_pipeline.sh
```

该脚本会执行：
1. 自动下载并转换数据集到 `data/real_splits`
2. 训练模型（默认 `mobilenet_v3_small`, 12 epochs）
3. 在测试集上评估并输出 Accuracy 与 Macro-F1

## 数据处理标准
- 删除损坏图片、异常尺寸图片
- 统一格式（如 `.jpg`）
- 统一分辨率（如 `224x224`）
- 按 7:2:1 划分 train/val/test
- 固定随机种子保证可复现


## 7. 快速开始

## 1) 克隆与环境准备
```bash
git clone <your-repo-url>
cd flower-recognition
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2) 数据准备
```bash
python3 scripts/download_flowers102.py \
  --root data/flowers102 \
  --output data/real_splits \
  --img-size 224
```

## 3) 模型训练
```bash
python scripts/train.py \
  --train-dir data/real_splits/train \
  --val-dir data/real_splits/val \
  --model mobilenet_v3_small \
  --epochs 20 \
  --batch-size 32 \
  --lr 1e-3 \
  --scheduler plateau \
  --patience 6 \
  --device auto \
  --output models/best_model.pth
```

高精度推荐命令：
```bash
python scripts/train.py \
  --train-dir data/real_splits/train \
  --val-dir data/real_splits/val \
  --model efficientnet_b0 \
  --epochs 30 \
  --batch-size 32 \
  --lr 5e-4 \
  --weight-decay 1e-4 \
  --scheduler plateau \
  --patience 8 \
  --min-delta 1e-4 \
  --device auto \
  --output models/best_model.pth
```

Apple Silicon (M1/M2/M3) 可尝试强制 MPS：
```bash
python scripts/train.py \
  --train-dir data/real_splits/train \
  --val-dir data/real_splits/val \
  --model efficientnet_b0 \
  --epochs 30 \
  --batch-size 32 \
  --lr 5e-4 \
  --device mps \
  --output models/best_model.pth
```

## 4) 模型评估
```bash
python scripts/evaluate.py \
  --test-dir data/real_splits/test \
  --weights models/best_model.pth \
  --model efficientnet_b0 \
  --device auto \
  --confusion-image models/confusion_matrix.png \
  --normalize-confusion \
  --misclassified-dir models/misclassified
```

评估后会生成：
- `models/confusion_matrix.png`：混淆矩阵可视化
- `models/misclassified/misclassified.csv`：错分样本清单
- `models/misclassified/<true_class>__to__<pred_class>/`：错分图片（按类别对分组）

## 5) 启动 API
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

## 6) 调用预测接口
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@demo.jpg"
```

## 7) 启动演示页面（可选）
```bash
python web/gradio_app.py
```

## 8. API 设计

## `GET /health`
- 说明：服务健康检查
- 返回示例：
```json
{
  "status": "ok"
}
```

## `POST /predict`
- 说明：上传花卉图片并返回预测结果
- 请求：`multipart/form-data`
  - `file`: 图片文件
- 返回示例：
```json
{
  "predicted_class": "sunflower",
  "predicted_display_name": "sunflower",
  "confidence": 0.9731,
  "topk": [
    {"class_name": "sunflower", "display_name": "sunflower", "score": 0.9731},
    {"class_name": "daisy", "display_name": "daisy", "score": 0.0182},
    {"class_name": "dandelion", "display_name": "dandelion", "score": 0.0059}
  ]
}
```

说明：
- `predicted_class` 是模型内部类别编号（如 `class_056`）
- `predicted_display_name` 是可读花名（如 `bishop of llandaff`）

## 9. 训练策略
- 使用迁移学习（冻结 backbone，先训练分类头）
- 后期解冻部分层进行微调
- 常用增强：`RandomResizedCrop`、`HorizontalFlip`、`ColorJitter`
- 优化器：`AdamW`
- 调度器：`CosineAnnealingLR` 或 `ReduceLROnPlateau`
- 早停：验证集 5 轮无提升则停止

## 指标建议
- Accuracy（主指标）
- Macro F1（类别均衡性）
- 混淆矩阵（错误分布）
- 推理延迟（工程可用性）

## 10. Docker 部署

## 构建镜像
```bash
docker build -t flower-recognition:latest .
```

## 运行容器
```bash
docker run -p 8000:8000 flower-recognition:latest
```

## 或使用 Compose
```bash
docker-compose up --build
```

## 11. 测试与质量
- 运行测试：
```bash
pytest -q
```
- 代码规范（可选）：
```bash
ruff check .
black .
```

