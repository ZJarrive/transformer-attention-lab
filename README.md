# Transformer 注意力实验室 · Transformer Attention Lab

[![CI](https://github.com/ZJarrive/transformer-attention-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ZJarrive/transformer-attention-lab/actions/workflows/ci.yml) · [版本记录 / Releases](https://github.com/ZJarrive/transformer-attention-lab/releases) · [反馈 / Issues](https://github.com/ZJarrive/transformer-attention-lab/issues/new/choose)

[在线演示 · Live demo](https://zjarrive.github.io/transformer-attention-lab/) · [训练代码 · Source](train.py) · [示例数据 · Results](results.json) · [贡献指南 · Contributing](CONTRIBUTING.md)

观察单层 Transformer 编码器怎样从一段数字中识别标记 9，比较四个注意力头的权重分布。

Explore a single Transformer encoder block trained to detect a marker token. Compare the four attention heads on the same example.

## 从一个样本开始 / Explore a sample

在演示中选一个含 9 的样本，找到 9 所在的列。查看矩阵首行，切换 Head 1 到 Head 4，比较 CLS 对标记位置的注意力。再换一个负例，观察该行的权重如何分布。

Pick an example containing 9. Locate its column and compare the first row across heads. That row is the CLS query. Try a negative example and compare where each head allocates attention.

## 本地运行 / Run locally

仅浏览演示时，在仓库根目录启动静态服务器，打开 [本地演示](http://127.0.0.1:8080/)。页面直接读取随仓库提供的 `results.json`。

To explore the bundled results, run this command in the repository root and open [the local demo](http://127.0.0.1:8080/).

```sh
python -m http.server 8080 --bind 127.0.0.1
```

## 训练与测试 / Train and test

已在 Python 3.11 和 CPU 版 PyTorch 上验证。激活虚拟环境后运行下列命令。样本由脚本本地生成。

Tested on Python 3.11 with CPU PyTorch. Activate a virtual environment and run these commands. The script generates data locally.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

运行 `python train.py` 会按默认轮数重新生成演示文件 `results.json`，刷新页面即可查看。模型初始化和批次打乱使用种子 42，训练集和测试集分别使用种子 1 和 2。不同环境下浮点结果可能有微小差异。

Run `python train.py` to replace `results.json` using the default epoch count, then refresh the page. Initialization and shuffling use seed 42. Training and evaluation data use seeds 1 and 2 respectively. Floating-point values may vary by environment.

## 模型与结果 / Model and results

序列长度为 9。首个数字 0 表示 CLS，其余数字从 1–8 随机产生。正例将一个位置替换为 9，负例保留原序列。两类数量相同。32 维嵌入叠加正弦位置编码后，依次经过四头自注意力、残差与层归一化、前馈网络和第二次残差与归一化。分类器读取首位输出。

Each sequence starts with CLS (0) followed by eight tokens sampled from 1–8. Half of the sequences have one token replaced with 9. The block uses 32-dimensional embeddings, sinusoidal positions, four attention heads, post-residual normalization and a feed-forward layer. The classifier reads the CLS output.

| 指标 / Metric | 随仓库提供的训练结果 / Bundled run |
| --- | ---: |
| 训练样本 / Training examples | 1200 |
| 测试样本 / Test examples | 240 |
| 参数量 / Parameters | 8930 |
| 训练轮数 / Epochs | 8 |
| 序列分类准确率 / sequence accuracy | 100.0% |

每个样本的 `attention` 为 4 × 9 × 9，依次对应注意力头、查询位置和键位置。每行权重之和约为 1。注意力大小描述该层的分配，无法单独证明某个标记对分类的因果作用。

Each sample includes an `attention` tensor with shape 4 × 9 × 9 (heads, queries, keys). Each row sums to about one. Attention weights alone do not establish causal importance for the classifier.

### 适用范围 / Scope

测试仅覆盖相同分布下的固定长度标记检测。论文中的翻译任务、解码器和语言理解能力均超出本实验范围。

The metric covers fixed-length marker detection on this synthetic distribution. Translation, decoding and language understanding are outside the scope of this experiment.

## 论文参考 / Reference

[Vaswani et al. (2017), Attention Is All You Need](https://arxiv.org/abs/1706.03762)
