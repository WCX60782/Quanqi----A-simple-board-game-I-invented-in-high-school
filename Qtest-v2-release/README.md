# 圈棋 Quanqi — 发行版 (v2)


## 规则 (v2)

- 棋盘 65×65，白方先手占据中心 (33,33)
- 禁止"十字"：落子不得使己方形成「中心 + 四正交邻位」同色五子（黑白双方均适用）
- 白方围成环后进入「狙击」阶段（4 回合 = 双方各 4 手 = 实际等价于7手）：
  - 黑方在狙击回合内围出比白环围住更多点的环 → 狙击成功，黑方获胜
  - 黑环与白环点数相等 → 和棋
  - 黑方未能反杀 （无环或环小）→ 白方获胜
- 正常对局中黑方成环 → 黑方获胜
-新增放大棋盘，玩家自弈

## 文件

| 文件 | 说明 |
| --- | --- |
| `quanqi_gui.py` | 图形界面（人机对战 / 玩家双控双方 / 局部缩放视图） |
| `quanqi_zero.py` | 训练主程序（self-play / train / cycle / arena / compare / tactics 等） |
| `train_loop.py` | 自动化多轮训练循环 |
| `quanqi_mcts_gpu.py` | Python 规则与 GPU MCTS |
| `quanqi_mcts.cpp` / `quanqi_search.cpp` | C++ 内核与求解器源码 |
| `quanqi_tree_ext_v1.pyd` | 已编译扩展（Windows x64 / Python 3.13） |
| `checkpoints/quanqi_zero.pt` | 已训练模型 |
| `data/` | 自对弈数据输出目录 |
| `Run.bat` | 启动图形界面 ，虚拟环境不同会失效|
| `build_ext.bat` / `Makefile` | 重新编译 C++ 扩展 |

## 环境搭建（Windows）

1. 安装 Python 3.13（x64）
2. 创建虚拟环境并安装依赖：

   ```bat
   python -m venv 313.venv
   313.venv\Scripts\pip install numpy pybind11
   313.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

3. 需要一块支持 CUDA 的 NVIDIA GPU

> 预编译的 `quanqi_tree_ext_v1.pyd` 仅适用于 **Windows x64 + Python 3.13**。
> 若换用其它 Python 版本，请用 `build_ext.bat`（需 MSVC 2022 BuildTools）重新编译；
> 删除该文件可回退到纯 Python 实现（速度较慢，仅供无编译环境时使用）。

## 运行GUI

双击 `Run.bat`，或在命令行执行：

```bat
313.venv\Scripts\python.exe quanqi_gui.py
```

## 训练

单轮「自对弈 + 训练 + 评估」：

```bat
313.venv\Scripts\python.exe quanqi_zero.py cycle --checkpoint checkpoints\quanqi_zero.pt --devices 0 --games 8 --simulations 256 --epochs 8
```

自动化多轮训练（跳过最终胜率测试）：

```bat
313.venv\Scripts\python.exe train_loop.py --rounds 5 --skip-arena
```

测量胜率（arena，结果实时写入 `data\arena_progress.txt`）：

```bat
313.venv\Scripts\python.exe quanqi_zero.py arena --games 100 --simulations 256 --batch-size 64 --devices 0 --checkpoint checkpoints\quanqi_zero.pt
```

## 文件校验

`quanqi_tree_ext_v1.pyd` 的编译时间应晚于 `quanqi_mcts.cpp` 的修改时间；
修改规则/内核后需重新编译扩展，否则运行会使用旧版扩展。
