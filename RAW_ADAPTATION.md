# DNF 单帧 RAW 对照适配

## 任务边界

`configs/raw/DNF-RAW-v1.0.yaml` 使用 DatasetGen 的单帧 packed RAW manifest。模型输入和输出均为
`B×4×H×W`、通道 `[R, Gr, Gb, B]`；输入 10-bit uint16 读取后除以 1023，GT 保持线性 HDR。
`metadata.npy` 用于 DatasetGen 正式 ISP，`alignratio.npy` 不参与输入或 GT 缩放。

DNF 原版 `SingleStageNet` 的主输出是经过 PixelShuffle 的 3 通道 RGB，不能直接当作 packed RAW。
本适配增加可配置的 `raw_output` 头：开启时将输入卷积设为四通道，最后输出四平面同分辨率 RAW，
关闭时保留原 RGB 路径。CID、MCC、多尺度编码解码主体不变；RAW 训练不使用 DNF 原有 RGB/RAW
双监督或多帧逻辑。损失为 `L1(mu(clamp(RAW/16, 0, 1)))`，`mu=5000`。

DatasetGen 正式评测将预测和 GT 经 `/16`、metadata 白平衡、learned demosaic、CCM、线性 RGB clamp
及 uint16 量化，逐样本计算 PSNR、SSIM、μ-PSNR、μ-SSIM，再按七个子集及 overall 汇总。测试严格取
manifest 的 `split=test`。本机 Windows 生成配置没有 test 视频，因此正式测试需在配置的 Linux 数据根运行。

## 训练与测试

环境使用现有 `seesr` conda 环境。启动时可选择一个或两个 CUDA ID；第二种使用 PyTorch DataParallel，
配置中的 batch size 表示每卡 batch，双卡时 DataLoader 会自动使用两倍全局 batch。
YAML 的 Linux 数据根、DatasetGen 代码根及评测 demosaic 权重路径来自 OneRestore RAW 配置。

```powershell
# 单卡 GPU 0
conda run -n seesr python runner.py -cfg configs/raw/DNF-RAW-v1.0.yaml --gpu-ids 0

# 双卡 GPU 0、1
conda run -n seesr python runner.py -cfg configs/raw/DNF-RAW-v1.0.yaml --gpu-ids 0,1

# 对一个保存的 checkpoint 执行正式 test，间隔 30 个样本保存一张，最多 30 张
conda run -n seesr python runner.py -cfg configs/raw/DNF-RAW-v1.0.yaml --test --checkpoint experiments/DNF-RAW-v1.0/single-frame/checkpoints/checkpoint_08_epoch_0400.pth --gpu-ids 0 --save-image-interval 30 --save-image-max 30

# 关闭结果图保存，指标仍覆盖全部 test 样本
conda run -n seesr python runner.py -cfg configs/raw/DNF-RAW-v1.0.yaml --test --checkpoint D:/path/to/checkpoint.pth --gpu-ids 0 --no-save-image
```

默认训练 400 epoch、余弦学习率，每 50 epoch 保存一次，共 8 个模型；每次 checkpoint 保存后完整测试
manifest 的 test split。可在 YAML 中调整总 epoch 与 `checkpoint_count`，两者必须整除以确保保存数量
准确。训练日志在每个进度点打印剩余 ETA；测试保存规则可通过 CLI 或 YAML 的
`test.save_image_interval`、`test.save_image_max` 调整，`save_image_max: 0` 表示不限制数量。

配置快照、日志、八个 checkpoint、四指标 CSV/JSON 和采样结果图写入
`experiments/DNF-RAW-v1.0/single-frame/`。`rawpy` 仅在 DNF 原有 RAW 文件读取分支需要；此单帧
DatasetGen `.npy` 适配不会调用它，数据集模块改为按需导入，避免因无关 RAW 文件依赖阻断 `.npy` loader。
环境安装了 TensorBoard 时也会写 TensorBoard 事件；未安装时训练仍写控制台和文件日志。
