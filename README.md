# stellasora-monolith-det

《星塔旅人》星塔探索 UI 目标检测库基于 ONNX Runtime 运行 D-FINE ONNX 模型，输出检测到的 UI 元素坐标与推断的当前画面场景类别

## 环境要求与安装

- Python `>= 3.12`

```bash
# uv
uv add stellasora-monolith-det

# pip
pip install stellasora-monolith-det
```

从本地源码安装：

```bash
# uv
uv sync

# pip
pip install -e .
```

## 快速开始

### 使用 `PIL.Image`

默认会自动从 Hugging Face Hub 下载并缓存固定版本的模型文件

```python
from PIL import Image
from stellasora_monolith_det import MonolithUIInfer

detector = MonolithUIInfer()
image = Image.open("screenshot.jpg")
result = detector(image)

print("场景:", result.category.name)
for item in result.items:
    print(
        f"{item.category.name}: score={item.confidence:.3f}, "
        f"bbox={item.bbox}, center={item.center}"
    )
```

### 使用 `numpy.ndarray`

传入 `numpy.ndarray` 时，数组必须为 `uint8` 类型、形状 `(H, W, 3)`，且通道顺序为 **RGB**（非 OpenCV 默认的 BGR）

```python
import numpy as np
from PIL import Image
from stellasora_monolith_det import MonolithUIInfer

detector = MonolithUIInfer()
rgb = np.asarray(Image.open("screenshot.jpg").convert("RGB"))
result = detector(rgb)

# 若使用 OpenCV 读取图像，需先转换通道顺序：
# rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
# 或 rgb = bgr[:, :, ::-1]
```

### 单次调用覆盖置信度阈值

```python
result = detector(image, threshold=0.7)
```

## 高级配置

### 指定本地模型文件

显式传入 `model_path` 时，不会导入 `huggingface_hub`，也不会发起网络请求

```python
from stellasora_monolith_det import MonolithUIInfer

detector = MonolithUIInfer(model_path="path/to/dfine_n_stellasora.onnx")
```

### 自定义缓存目录与离线模式

```python
from stellasora_monolith_det import MonolithUIInfer

detector = MonolithUIInfer(
    cache_dir="./models",
    local_files_only=True,
)
```

### 自定义 ONNX Runtime 执行提供程序与会话选项

```python
from onnxruntime import SessionOptions
from stellasora_monolith_det import MonolithUIInfer

sess_options = SessionOptions()
sess_options.intra_op_num_threads = 4

detector = MonolithUIInfer(
    providers=["CPUExecutionProvider"],
    sess_options=sess_options,
)
```

## 公开 API 参考

顶层包 `stellasora_monolith_det` 导出以下符号：

- `MonolithUIInfer`
- `DetectionResult`
- `DetectionItemResult`
- `ImageCategory`
- `ItemCategory`
- `ImageInput`（`PIL.Image.Image | numpy.typing.NDArray[np.uint8]`）
- `BBox`（`tuple[float, float, float, float]`）

### `MonolithUIInfer`

构造参数均为 keyword-only：

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `model_path` | `str \| Path \| None` | `None` | 本地 ONNX 模型路径；为 `None` 时从 Hugging Face Hub 解析默认模型 |
| `threshold` | `float` | `0.5` | 默认置信度阈值，范围 `[0, 1]` |
| `cache_dir` | `str \| Path \| None` | `None` | 传递给 `hf_hub_download` 的缓存目录 |
| `local_files_only` | `bool` | `False` | 为 `True` 时仅读取本地缓存，不发起网络请求 |
| `providers` | `Sequence[Provider] \| None` | `None` | ONNX Runtime 执行提供程序列表；为 `None` 时默认 `["CPUExecutionProvider"]` |
| `sess_options` | `SessionOptions \| None` | `None` | 传递给 `onnxruntime.InferenceSession` 的会话配置 |

- **只读属性**：`threshold: float`，返回当前默认置信度阈值
- **调用签名**：`__call__(self, image: ImageInput, *, threshold: float | None = None) -> DetectionResult`
- **异常说明**：
  - `FileNotFoundError`：指定了 `model_path` 但文件不存在
  - `ValueError`：`threshold` 不在 `[0, 1]` 范围内、`providers` 为空序列，或 `numpy.ndarray` 不满足 `dtype=uint8` / 形状 `(H, W, 3)`
  - `TypeError`：`image` 既非 `PIL.Image.Image` 也非 `numpy.ndarray`，或模型输出类型不符合预期

### `DetectionResult`

冻结且使用 `slots` 的 dataclass，表示单张图像的检测结果：

- `category: ImageCategory`：由检测项推断的高层场景类别
- `items: list[DetectionItemResult]`：满足置信度阈值的检测项列表
- `DetectionResult.init(items: list[DetectionItemResult]) -> Self`：根据 `items` 推断 `category` 并构造实例判定规则为累加各 `ImageCategory` 对应 `ItemCategory` 的置信度并取总分最高者；总分相同时取单条置信度最高者；未命中任何场景专属元素时返回 `ImageCategory.UNKNOWN`

### `DetectionItemResult`

冻结且使用 `slots` 的 dataclass，表示单个检测到的 UI 元素：

- `category: ItemCategory`：预测的 UI 元素类别
- `confidence: float`：模型置信度分数
- `bbox: BBox`：原图像素坐标系下的边界框 `(x1, y1, x2, y2)`
- `center: tuple[float, float]`（属性）：边界框中心点坐标 `((x1 + x2) / 2, (y1 + y2) / 2)`

## 类别定义

### `ItemCategory`

| ID | 枚举名 | 说明 |
| :---: | :--- | :--- |
| `0` | `POTENTIAL_CARD` | 普通潜能卡（潜能选择界面中的可选卡片） |
| `1` | `CORE_CARD` | 核心潜能卡（核心潜能选择界面中的可选卡片） |
| `2` | `SHOP_ITEM` | 商店在售商品项（可购买） |
| `3` | `SHOP_ITEM_SOLD` | 商店已售罄商品项 |
| `4` | `EVENT_PANEL` | 随机事件主面板区域 |
| `5` | `EVENT_OPTION` | 随机事件选项条目 |
| `6` | `REFRESH_BTN` | 刷新按钮（通用元素，不参与场景分类） |
| `7` | `COIN_HUD` | 货币数量 HUD 显示区（通用元素，不参与场景分类） |

### `ImageCategory`

| 枚举名 | 关联的 `ItemCategory` | 说明 |
| :--- | :--- | :--- |
| `UNKNOWN` | `()` | 未检测到场景专属元素时的未知或非目标界面 |
| `SHOP` | `SHOP_ITEM`, `SHOP_ITEM_SOLD` | 商店界面 |
| `EVENT` | `EVENT_PANEL`, `EVENT_OPTION` | 随机事件界面 |
| `POTENTIAL_CHOICE` | `POTENTIAL_CARD` | 普通潜能选择界面 |
| `CORE_POTENTIAL_CHOICE` | `CORE_CARD` | 核心潜能选择界面 |

## 默认模型

| 项目 | 值 |
| :--- | :--- |
| Hugging Face 仓库 | https://huggingface.co/undefined-ux/stellasora-tower-ui-detection-dfine |
| 文件路径 | `model/dfine_n_stellasora.onnx` |
| 固定 Revision | `e3790fb4b10e5c84971f5831d0e6273a4420ef96` |

模型输入尺寸为 `640 × 640`（双线性插值缩放至 RGB `float32`，归一化至 `[0, 1]`）

## 开发与检查

```bash
ruff check src
ruff format --check src
mypy
```

## 许可证

本项目基于 MIT 许可证开源，详见 [LICENSE](LICENSE)
