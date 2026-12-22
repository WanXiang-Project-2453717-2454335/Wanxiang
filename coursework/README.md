# 天气状态转移与次日光伏功率预测

《随机过程》期末作业　[实验报告](实验报告.pdf) · [课堂汇报](汇报.pptx)

本项目复现明月·万象路线 B 的光伏功率滚动评测，比较不同辐照变化下的预测误差，并在三个模拟场站上检验天气延续与切换时历史观测的作用。

## 第三题自测

在本目录运行。评测程序 `run.py` 调用 `solution.py`，读取同目录下的 `train.csv`。自测只需 NumPy 和 pandas。

```bash
python -m pip install numpy==2.1.3 pandas==2.3.3
python run.py
```

默认验证取各站 12 月 7、15、23、31 日，昨日值法的 nMAE 为 2.4727%，本组模型为 1.4981%。

文件评测使用 `python run.py input predictions.csv`。将课程提供的 `history.csv` 和 `forecast.csv` 放入 `input/`。每个样本输入同站七天历史和一天预报，输出按预报时间排列的 96 个功率值，单位为 MW。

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

实验结果写入 `results/`。验证排名和测试误差见 `pvod/validation_scores.csv`、`pvod/test_scores.csv`，场景比较见 `scenes.csv`，第三题分组误差与配对比较见 `summary.csv`、`change.csv`。

参数搜索种子为 0，抽图种子为 42。第三题预测过程确定，八日区组重抽样使用 NumPy 种子 2025，重复 5,000 次。
