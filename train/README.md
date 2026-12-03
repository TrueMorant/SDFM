

## 文件结构

```text
train.py                 训练入口
evaluate.py              独立评测入口
check_data.py            只检查路径和 20 帧约束，不构建缓存
configs/standard.yml     唯一标准配置，路径均相对本目录
models/unet.py           与U-Net 权重键名兼容的网络
datasets/raw_io.py       RAW/Bayer 读取、归一化、几何增强、按帧 mmap 缓存
datasets/dark_frames.py  限定前 20 张暗场、差分 patch 和固定暗帧读取
datasets/dfr_sampling.py AIR/Div 选择和最近区间权重复用
datasets/train_dataset.py训练内容、倍率和连续 ISO 采样
datasets/noise.py        保留的标准噪声合成
engine/trainer.py        优化、缩放、验证、日志和权重保存
engine/inference.py      固定暗帧减除、单阶段推理、sqrt2
engine/evaluator.py      按 manifest 读取并评测 ELD/SID
engine/metrics.py        浮点 RAW PSNR/SSIM，无真值亮度对齐
utils/runtime.py         相对路径、随机状态和断点管理
manifests/               仅相对路径的数据索引，不包含图像
tests/                   合成数据回归测试
data/                    数据目录
```

## 准备数据

安装依赖：

```bash
python -m pip install -r requirements.txt
```

自行将 RAW 数据放入下列位置。这里是所需数据结构说明，并非已附带文件。

```text
data/
  SID/Sony/long/          SID 长曝光训练及参考图
  SID/Sony/short/         SID 评测短曝光图
  ELD/SonyA7S2/scene-1/   ELD 场景 1，其他 scene-2 至 scene-10 同理
  dark/ISO50/            暗场原始文件；每 ISO 至少 20 张
  dark/ISO64/
  ...
  dark/ISO25600/
```

暗场也支持纯数字目录名；训练和测试使用同一份按文件名排序的前 20 张选择。
不要混入不同尺寸、不同曝光设置或重复 ISO 的文件夹。
附带索引由当前工程的 SID/ELD 索引机械转换为相对路径：SID 训练 161 个内容条目、
SID 评测 129 对、ELD 评测 60 对。ELD 沿用最近长曝光参考选择。
可修改 `paths.data`、`paths.dark` 等相对目录，所有 manifest 图像路径相对 `paths.data`。

```bash
python check_data.py -f configs/standard.yml
```

## 开始训练与评测

在本目录执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
python train.py -f configs/standard.yml
```

输出保存在 `outputs/standard/`：

- `last_checkpoint.pth`：每轮保存模型、Adam 状态、epoch、配置及 RNG 状态。
- `best_model.pth`：验证分数最好的纯模型权重。
- `model_eXXXX.pth`：周期性权重。
- `train_eXXXX.json`、`eval_eXXXX.json`：训练记录和逐图验证指标。
- `dark_frame_manifest.json`：每个 ISO 实际使用的 20 张暗场文件名。

断点续训：

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py -f configs/standard.yml \
  --resume outputs/standard/last_checkpoint.pth
```

独立评测：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py -f configs/standard.yml \
  --checkpoint outputs/standard/best_model.pth \
  --output outputs/standard/test_metrics.json
```

## 验证代码

```bash
python -m unittest discover -s tests -v
```


