# OracleBox · 点格棋 AI

**National15 v6** · 5 × 5 Dots and Boxes · C++17 · Python 标准库

在一个角落补上最后一条边，拿到格子后还能再走一次。到了残局，主动让出两个格子有时反而能拿到更长的一条链。OracleBox 将神经网络引导的蒙特卡洛树搜索与精确残局求解结合，在浏览器中提供计时、人机对弈和棋谱回放。

[引擎](national15.cpp) · [棋盘](OracleBox_National15.html) · [本地服务](local_server.py) · [回归测试](tests)

## 运行第一局

准备 64 位 Python 3.10+ 和支持 C++17 的 g++。Windows 可用 MinGW-w64，确保终端能找到 `g++`。在仓库根目录执行

```sh
python local_server.py
```

首次启动自动编译到 `bin/`，随后加载随仓库提供的 [权重](data/weights.bin)。无需安装 Python 包或另行下载模型。默认使用 CPU，本地服务仅监听 [127.0.0.1:8765](http://127.0.0.1:8765/)。

1. 打开「对局设置」，让程序执白，你先手。首次体验可将单步上限设为 1 秒。
2. 新建对局并开始计时。点击两个相邻点，或输入 `0,1`，确认落子后等待引擎应手。
3. 用撤回与重做比较变化。在「着法记录」中导出棋谱。结束时在终端按 Ctrl+C。

端口已占用时运行 `python local_server.py --port 8766 --no-browser`，手动打开 [备用地址](http://127.0.0.1:8766/)。只打开 HTML 文件无法启动引擎。

## 引擎怎么工作

| 层 | 职责 |
| --- | --- |
| [网页棋盘](OracleBox_National15.html) | 选择边、确认着法、计时、显示引擎状态与导出记录 |
| [Python 桥接层](local_server.py) | 验证 60 条边的落子历史，计算得分和行棋方，管理常驻进程 |
| [C++ 搜索](national15.cpp) | FP32 推理、搜索树复用、精确求解、用时分配和可中断的后台思考 |

棋盘含 6 × 6 个点、25 个格子。横边和竖边用 0 到 10 的整数对表示，且 `x + y` 为奇数。补上一条边可能同时封闭两个格子。下面的例子可在根目录直接用 Python 运行。

```python
from local_server import apply

edges = [(1, 0), (1, 2), (0, 1), (3, 0), (3, 2), (4, 1), (2, 1)]
turn, moves, scores = apply([dict(x=x, y=y) for x, y in edges])
assert moves[-1]["gain"] == 2
assert scores == [2, 0] and turn == 0
```

## 时间与内存

- 默认单方 900 秒。每方前四次已确认落边的计划用时上限为每手 10 秒，短时限按比例缩放。连续得分时按实际落边计数。
- [配置](engine_config.json) 中的旧默认容量组合会被 v6 自动提升为 100 万节点、1,048,576 个神经网络缓存项和 1,024 MiB 精确搜索置换表。4 GiB 是引擎管理预算，系统还需为其他进程预留内存。
- 引擎只接受匹配的 KGCKPT03 权重。仓库所附文件为 12,299,435 字节，SHA-256 为 `5c6648ad61410392199f431565eef2d13d91c83dd3efaa8480d28151331c97e6`。

## 验证与维护

```sh
python -m unittest discover -s tests -v
```

时间策略测试覆盖先后手、短时限、撤回、连续得分及一次实际搜索。Windows 另测 HTTP 服务启动、模型身份和合法应手。修改 C++ 后需要重新编译，例如在首次启动创建 `bin/` 后执行

```sh
g++ -std=c++17 -O3 -DNDEBUG -pthread national15.cpp -o bin/national15_windows.exe
```

Linux 将输出名改为 `bin/national15_linux`。本仓库聚焦 National15 本地对战版，不含训练流水线、比赛记录和其他参赛程序。
