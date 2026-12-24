# 数据结构说明

本文对应的版本：`region_map.py`（12 月 4 日版）和 `region_painter.py`（带十字准星的版本）。

## 0. 先读这个：Python 里的"类型"怎么看

Python 是动态类型语言：变量本身没有类型，类型属于"值"。所以 `self.labels = self._segment()` 这一行看不出 `labels` 是什么。和 C / Java 对比一下：

| | C / Java | Python + NumPy |
| --- | --- | --- |
| 变量声明 | `int32_t labels[H][W];` | `labels = ...`（不写类型） |
| 类型写在哪 | 变量上，编译时检查 | 值上，运行时才知道 |
| 数组 | 固定类型、固定大小 | `np.ndarray`：和 C 数组一样有固定的元素类型（`dtype`）和形状（`shape`） |
| 列表 | `ArrayList<Object>` | `list`：长度可变，元素可以是任意东西 |
| 结构体 | `struct` / `class` | `dict`、`tuple`，或者 `class` |

本项目里几乎所有图像数据都是 **`np.ndarray`**。理解它只需要三个属性：

```python
a.dtype   # 元素类型：uint8（0~255）、int32、float32、bool ……
a.shape   # 形状：(H, W) 是二维图，(H, W, 3) 是 RGB 图，(N, 2) 是 N 个点
a.ndim    # 维数
```

不确定一个变量是什么时，在代码里临时加一行：

```python
print(type(x), getattr(x, "dtype", ""), getattr(x, "shape", ""))
```

**两条全项目通用的约定，最容易搞混：**

1. **数组下标是 `[y, x]`（先行后列），点坐标是 `(x, y)`。** `labels[y, x]` 是第 y 行第 x 列；而 `cuts` 里的点、鼠标坐标、OpenCV 的绘图函数用的都是 `(x, y)`。
2. **矩形范围用"切片元组"表示：** `bb = (slice(y0, y1), slice(x0, x1))`，`labels[bb]` 就取出这个矩形（左闭右开）。它本身是 `tuple[slice, slice]`，不是数组。

下文中，H、W 是线稿的高和宽（像素）。

---

## 1. `RegionMap`：区域图引擎（region_map.py）

### 1.1 核心数据

| 属性 | 类型 | dtype / 形状 | 含义 |
| --- | --- | --- | --- |
| `line` | `np.ndarray` | `uint8`, `(H, W)` | 线稿灰度图。0 = 黑，255 = 白 |
| `free` | `np.ndarray` | `bool`, `(H, W)` | 可填像素：`line > thresh` 为 True。False 的就是线条 |
| `labels` | `np.ndarray` | `int32`, `(H, W)` | **区域图**：每个像素属于哪个区域。编号从 1 开始，0 不用。线条像素也有编号（一条线由两侧区域各分一半） |
| `col` | `np.ndarray` | `uint8`, `(cap, 3)` | 颜色表：`col[id] = (R, G, B)`。`cap ≥ next_label`，不够时 `_ensure` 按两倍扩容 |
| `filled` | `np.ndarray` | `bool`, `(cap,)` | `filled[id]`：这个区域填了色没有。为 False 时，`col[id]` 的值不会显示 |
| `next_label` | `int` | — | 下一个新区域的编号。有效编号是 `1 .. next_label-1` |
| `radius` | `int` | — | 自动分割时球的最大半径 r |
| `thresh` | `int` | — | 二值化阈值（0~255） |
| `cuts` | `list[np.ndarray]` | 每条 `int32`, `(N, 2)`，每行 `(x, y)` | 画过的切割线（已含端点延伸），重新分割时重新套用 |
| `_vcol` | `np.ndarray` 或 `None` | `int16`, `(cap,)` | 区域视图的配色：`VIEW_PALETTE` 里的序号，-1 = 还没分配。由区域图推出来的，不存进工程文件，也不参与撤销 |
| `_vcol_check` | `bool` | — | 区域图变过（切割、合并、撤销/重做），下次刷新时要检查相邻区域有没有撞色 |

**最关键的关系：颜色挂在区域上，不挂在像素上。** 某个像素显示的颜色是：

```python
lab = labels[y, x]                           # int：区域编号
color = col[lab] if filled[lab] else 白色     # (R, G, B)
```

整张图一次性算出来（NumPy 的"花式索引"，等于对每个像素查表）：

```python
rgb = col[labels]        # labels 是 (H, W)，结果是 (H, W, 3)
```

### 1.2 撤销 / 重做

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `undo_stack` | `list[tuple]` | 每个元素是 `(bb, before, after)`，最多 60 个 |
| `redo_stack` | `list[tuple]` | 同上 |

元组里的三个东西：

| 元素 | 类型 | 含义 |
| --- | --- | --- |
| `bb` | `tuple[slice, slice]` 或 `None` | 这次操作改了哪个矩形；只改颜色时是 `None` |
| `before` / `after` | `dict` | 操作前 / 后的状态（由 `_state(bb)` 生成，键如下） |

`_state(bb)` 返回的 `dict`：

| 键 | 类型 | 含义 |
| --- | --- | --- |
| `"lab"` | `np.ndarray int32 (h, w)` 或 `None` | `labels[bb]` 的副本；`bb` 为 `None` 时不存 |
| `"col"` | `np.ndarray uint8 (cap, 3)` | 整个颜色表的副本 |
| `"fil"` | `np.ndarray bool (cap,)` | 整个 `filled` 的副本 |
| `"nxt"` | `int` | `next_label` |
| `"cuts"` | `list[np.ndarray]` | 切割线列表（浅拷贝，线本身不复制） |
| `"radius"`, `"thresh"` | `int` | 分割参数 |

### 1.3 重画范围

| 属性 | 可能的值 | 含义 |
| --- | --- | --- |
| `dirty` | `"all"`（`str`） | 整张重画（刚打开、重新分割后） |
| | `tuple[slice, slice]` | 只重画这个矩形 |
| | `None` | 没有要重画的 |

界面读完 `dirty` 后会把它设回 `None`。

### 1.4 函数的输入和输出

| 函数 | 参数 | 返回值 |
| --- | --- | --- |
| `label_at(x, y)` | `int, int` | `int`（区域编号），越界时 `None` |
| `fill(x, y, color)` | `int, int, (R, G, B)` | `int`（被填的编号）或 `None` |
| `clear_fill(x, y)` | `int, int` | `int` 或 `None` |
| `pick(x, y)` | `int, int` | `tuple[int, int, int]` 或 `None` |
| `cut(points)` | 点列：`list[(x, y)]` 或 `(N, 2)` 数组，`float` 也行 | `dict`：`{"split": 切开的区域数, "new": 新增的区域数}` |
| `merge(points)` | 同上 | `int`：被并进来的区域数 |
| `resegment(radius, thresh, replay_cuts)` | `int, int, bool` | `None` |
| `view_rgb(mode, bb)` | `"fill"` 或 `"regions"`，矩形或 `None` | `np.ndarray uint8 (h, w, 3)` |
| `update_view_colors()` | — | 矩形或 `None`：因为避开邻居而改了显示颜色的区域范围 |
| `flats_rgba()` | — | `np.ndarray uint8 (H, W, 4)`，未填色处 alpha = 0 |
| `composite_rgb()` | — | `np.ndarray uint8 (H, W, 3)` |

### 1.5 切割内部用到的临时数据

| 名字 | 类型 | 含义 |
| --- | --- | --- |
| `C` / `on` | `uint8` / `bool`, `(H, W)` | 切割线画成的 1px 墙 |
| `affected` | `np.ndarray int32 (k,)` | 切割线经过的区域编号 |
| `M` | `bool`, 区域外接矩形大小 | 当前处理的区域 |
| `pre` / `post` | `int32` | 切割前 / 后的连通分量编号图（`cv2.connectedComponents` 的输出） |
| `real` | `list[int]` | 足够大（≥ `max(20, r²)` 像素）的切割后分量 |
| `seed` / `assign` | `int32` | 1..K = 分给第几块，0 = 还没分 |

### 1.6 `_StrokeSide`：判断像素在线的哪一边

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `p` | `np.ndarray float64 (N, 2)` | 折线的点 `(x, y)`，已换算到当前窗口的坐标，去掉了重复点 |

`sides(shape, origin, reach)` 返回 `(near, side)`：

- `near`：`bool (h, w)`
- `side`：`int8 (h, w)`，+1 = 左侧，−1 = 右侧，0 = 太远或正好在线上

### 1.7 工程文件 `.rpz`

`.rpz` 就是 NumPy 的压缩包（`np.savez_compressed`），里面是这些数组：

| 键 | dtype / 形状 | 内容 |
| --- | --- | --- |
| `line` | `uint8 (H, W)` | 线稿 |
| `labels` | `int32 (H, W)` | 区域图 |
| `col` | `uint8 (next_label, 3)` | 颜色表（只存有效部分） |
| `filled` | `bool (next_label,)` | 是否已填 |
| `radius`, `thresh` | 标量 | 分割参数 |
| `cut_pts` | `int32 (所有点数, 2)` | 所有切割线的点首尾相接 |
| `cut_lens` | `int32 (切割线条数,)` | 每条线有几个点，用来把 `cut_pts` 切回一条条线 |
| `version` | 标量 | 文件格式版本（目前是 1） |

可以直接在 Python 里打开查看：

```python
import numpy as np
d = np.load("xxx.rpz")
for k in d.files:
    print(k, d[k].dtype, d[k].shape)
```

---

## 2. `trapped_ball.py`：自动分割

| 函数 | 输入 | 输出 |
| --- | --- | --- |
| `load_line_art(path)` | `str` | `uint8 (H, W)` 灰度图（透明背景会先铺白） |
| `binarize(img, thresh)` | 任意图像, `int` | `bool (H, W)`：True = 可填 |
| `trapped_ball_segment(img, radii, ...)` | 图像, `tuple[int, ...]` | `int32 (H, W)`：区域编号 1..n |
| `disk(r)` | `int` | `uint8 (2r+1, 2r+1)` 圆形结构元素 |

---

## 3. 界面（region_painter.py）

### 3.1 `Canvas`（画布）

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `scale` | `float` | 显示倍率（0.05 ~ 16） |
| `views` | `dict[str, np.ndarray]` | `{"fill": uint8 (H,W,3), "regions": uint8 (H,W,3)}`，两种显示图 |
| `qviews` | `dict[str, QImage]` | 同一块内存的 QImage 包装（不复制）。改 `views` 里的数组，画面就跟着变 |
| `line` / `line_q` | `uint8 (H,W)` / `QImage` | 线稿，用"正片叠底"画在最上面 |
| `stroke` | `list[tuple[float, float]]` | 正在画的切割 / 合并线，图像坐标 `(x, y)`，可以有小数 |
| `hover_label` | `int` 或 `None` | 鼠标下的区域编号 |
| `hover_img` | `tuple[int, int, QImage]` 或 `None` | `(x0, y0, 高亮图)`，只覆盖该区域的外接矩形 |
| `mouse` | `QPointF` 或 `None` | 鼠标位置（画布坐标，单位是屏幕像素），十字准星画在这里 |
| `pan_from` | `QPoint` 或 `None` | 平移中时的上一个鼠标位置 |
| `space` | `bool` | 空格键是否按着 |

**坐标换算：** 画布坐标 ÷ `scale` = 图像坐标。图像上第 i 个像素占 `[i, i+1)`。交给引擎切割之前，坐标会减 0.5，对齐像素中心。

### 3.2 `MainWindow`（主窗口）

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `rm` | `RegionMap` 或 `None` | 当前打开的区域图 |
| `path` | `str` 或 `None` | 打开的线稿或工程路径 |
| `project_path` | `str` 或 `None` | 工程保存路径（还没存过时是 `None`） |
| `tool` | `str` | `"fill"`、`"cut"`、`"merge"` 三选一 |
| `view` | `str` | `"fill"` 或 `"regions"` |
| `color` | `QColor` | 当前颜色 |
| `recent` | `list[str]` | 最近颜色，十六进制字符串，如 `"#f08c8c"`，最多 16 个 |

---

## 4. 一张图串起来

```console
线稿文件 ──load_line_art──▶ line: uint8 (H,W)
                               │ binarize
                               ▼
                          free: bool (H,W)
                               │ trapped_ball_segment
                               ▼
                         labels: int32 (H,W) ◀── cut / merge 修改它
                               │
           col: uint8 (cap,3) ─┤  col[labels]（查表）
        filled: bool (cap,)  ──┘
                               ▼
                      显示图 / 平涂: uint8 (H,W,3 或 4)
```
