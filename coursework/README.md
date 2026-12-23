# 天气状态转移与次日光伏功率预测

《随机过程》期末作业　[实验报告](实验报告.pdf) · [课堂汇报](汇报.pptx)

本项目复现明月·万象路线 B 的光伏功率滚动评测，比较不同辐照变化下的预测误差，并研究怎样根据次日预报调整昨日天气状态对功率预测的影响。第三题保持五项特征不变，对比无转移修正、两种固定指数和自适应指数在天气延续日和切换日的表现。

## 提交材料索引

| 材料 | 用途 |
| --- | --- |
| [实验报告](实验报告.pdf) · [课堂汇报](汇报.pptx) | 查阅研究问题、数学推导、实验结果与小组分工 |
| [pvod.py](pvod.py) · [evaluate.py](evaluate.py) | 复现万象滚动评测、方法对比、误差分析与第三题消融实验 |
| [solution.py](solution.py) · [run.py](run.py) · [train.csv](train.csv) | 查看自主预测方法，使用课程评测程序和公开数据自测 |
| [requirements.txt](requirements.txt) | 安装复现三题实验所需的依赖 |

仅运行第三题自测时，按下一节安装 NumPy 和 pandas 即可。复现全部实验时，请按“复现实验”一节先运行 `pvod.py`，再运行 `evaluate.py`。

## 第三题自测

在本目录运行。评测程序 `run.py` 调用 `solution.py`，读取同目录下的 `train.csv`。自测只需 NumPy 和 pandas。

```bash
python -m pip install numpy==2.1.3 pandas==2.3.3
python run.py
```

默认验证取各站 12 月 7、15、23、31 日，昨日值法的 nMAE 为 2.4727%，本组模型为 1.3643%。

文件评测使用 `python run.py input predictions.csv`。将课程提供的 `history.csv` 和 `forecast.csv` 放入 `input/`。每个样本输入同站七天历史和一天预报，输出列依次为 `case_id,time,prediction_mw`。程序在内部按时间排序，按每个样本原始预报行序输出 96 行，单位为 MW。

## 复现实验

运行环境为 Windows x64、CPython 3.12.16 和 Git。请在独立的 Python 3.12 环境下安装 [完整依赖](requirements.txt)。

```bash
python -m pip install -r requirements.txt
```

**第一、二题** 使用 [明月·万象](https://github.com/SLAI-wanxiang-automl/Wanxiang) 的固定版本，数据文件为仓库内的 `packages/energy-expert/dataset/PVOD/station00.csv`。以下命令将该版本单独检出到相邻目录。

```bash
git clone https://github.com/SLAI-wanxiang-automl/Wanxiang.git ../Wanxiang-PVOD
git -C ../Wanxiang-PVOD checkout --detach 065315cc5542dcdc6963332a47c5f21e691dbae8
python -X utf8 pvod.py ../Wanxiang-PVOD
```

**第三题** 使用随附的三个场站 2025 年数据，独立运行以下命令即可复现基准比较、消融和分组检验。若已运行前两题，该命令还会绘制报告图 2、图 3。

```bash
python -X utf8 evaluate.py
```

实验结果写入 `results/`。验证排名和测试误差见 `pvod/validation_scores.csv`、`pvod/test_scores.csv`，场景比较见 `scenes.csv`，第三题各组误差和配对差值见 `summary.csv` 与 `change.csv`。`no_transition` 保留七日温差，仅去除七日滤波后的状态转移修正，`constant`、`ungated` 分别取固定指数 0.65、0.85，`full` 按预报与昨日状态动态调权。`signal.csv` 统计各指数组的实际切换比例，`by_period.csv` 按时段比较切换日误差。

参数搜索种子为 0，抽图种子为 42。第三题预测过程确定，八日区组重抽样使用 NumPy 种子 2025，重复 5,000 次。

## 评价与复核

三个场站分别采用前 93、173、253 天的训练数据，每轮固定模型预测随后 80 天。720 个场站日的 nMAE 为 2.5856%，课程岭回归为 3.4284%。每个 8 天区间取末日得到 90 个不重叠样本，两者分别为 2.7004% 与 3.6707%。分组与误差差值按原始数值计算后舍入。默认自测和逐日回放均来自公开数据，不能代表正式盲测成绩。

预测接口要求同站、完整的 15 分钟网格，时间戳唯一。模型在站内按时序拟合，预测时只使用当前样本的七天观测和当天预报。接口自检用 36 个公开样本检查文件交错排序、四种行序、重复行索引、全零辐照、输入与模型不变性，详见 results/interface.txt。该自检不计入精度统计。乱序测试随机种子为 7、42、43 和 2025。

- 表 5 对应 transition.csv，表 6 至表 8 对应 summary.csv。jump_1 与 jump_2 分别表示事后跨一档与跨两档。
- 表 9 对应 summary.csv 与 intervals.csv。grid 使用首末正值中点、正值点数及 1.2 次幂。single_slope 每站仅拟合一个起伏系数。yesterday_only 取消七日递推，仍保留转移矩阵与七日温差。ols 在相同白昼样本上改用普通最小二乘。mean_target 仅用总量比，no_temp_state 去除状态估计中的实测温度波动，interpolated 用累计权重中点线性插值代替跨日离散中位数。
- 表 10 对应 by_period.csv。图 4 根据 examples.csv 绘制，按固定指数 0.85 与自适应方法的误差差值，从 297 个切换日中选取两个极值。
- 运行 evaluate.py 会在当前源码目录下生成 results 子目录。请在可写目录中解压，使用正常 Python 模式运行，以保留测试断言。
