# pairwise-splat-depth-bin-sort

## 领域

游戏、图形与多媒体

## 主题

三维高斯泼溅排序与页表

## 说明

深度区间排序、索引双缓冲、协方差正则。

初始状态下 `graphics/splat.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
