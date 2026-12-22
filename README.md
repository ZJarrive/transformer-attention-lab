# Transformer 注意力实验室

[在线演示](https://zjarrive.github.io/transformer-attention-lab/)

观察多头自注意力怎样在合成标记检测任务中建立 token 之间的关系。

## 论文与方案

参考 [Vaswani 等，Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)。本项目实现原始论文中的编码器核心结构（多头缩放点积注意力由 PyTorch MultiheadAttention 计算、正弦位置编码、残差和 LayerNorm、前馈网络）。数据为教学用合成序列，分类头用于标记检测实验。

独立训练集和测试集由固定随机种子生成。序列开头为 CLS（0），其余为 1–8；正例包含一个标记 9，负例不含。训练编码器判断标记是否存在。

模型流程：Token Embedding → 正弦位置编码 → 多头自注意力 → 残差与归一化 → 前馈网络 → 分类

## 安装与训练

```bash
python -m pip install -r requirements.txt
python train.py
```

脚本使用 CPU 和固定随机种子，按批训练、在独立测试集评估，并导出 results.json。结果包含损失、准确率、实际预测样本以及可视化数据。

## 网页演示

运行 `python -m http.server 8080`，访问 http://localhost:8080 。页面读取真实的训练输出，可以选择测试样本，查看结构、预测和损失。也支持 GitHub Pages。

本项目为论文核心结构的教学实现，实验数据和任务采用可复现的合成样例。


## 实测结果

合成独立测试集：240 个样本。准确率 100.0%。训练样本 1200 个，共 8 轮；完整记录见 results.json。

