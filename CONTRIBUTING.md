# 参与贡献 / Contributing

## 反馈问题 / Report a problem

请附上可复现步骤、Python 和 PyTorch 版本，或浏览器名称及视口宽度。涉及预测差异时，请注明样本编号、注意力头编号、涉及的查询位置和键位置。

Include reproduction steps, Python and PyTorch versions or browser and viewport size. For prediction issues include the sample, head, query and key indices.

## 适合尝试的改进 / Where to start

尝试增加按注意力头汇总的 CLS 视图，或对比含多个标记的分布外样本。修改序列长度时，同时检查位置编码容量、CLS 索引和热图行列。

Ideas include an overview of CLS attention across heads and evaluation on sequences containing multiple markers. If you change sequence length, verify positional capacity, the CLS index and heatmap dimensions.

## 验证改动 / Check your change

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

测试覆盖样本标签、奇数维位置编码、注意力矩阵和分类输出的一致性，也会实际训练两轮并验证导出的数据。实验期间请使用 `--output` 指定单独文件。如需更新公开样本，请按默认参数运行 `python train.py`，并在 PR 中记录环境、修改原因和指标变化。修改图表后请按 [README](README.md) 启动演示，切换样本并检查手机窄屏显示。

Tests cover label construction, odd-width positional encoding, attention normalization and prediction consistency. They also train for two epochs and validate the exported data. Use `--output` to keep experimental results separate. To update the published sample, run `python train.py` with defaults and describe the environment, rationale and metric changes in the pull request. For presentation changes, follow the [README](README.md) to serve the demo, switch samples and check a narrow viewport.

## 版本发布 / Releases

维护者在 [CHANGELOG.md](CHANGELOG.md) 中为新版本增加形如 `## v0.1.0` 的小节，并同步更新仓库中的版本号。主分支检查通过后，在对应提交上推送 `vX.Y.Z` 标签。GitHub Actions 会为标签重新测试，成功后将该小节作为 GitHub Release 说明。

Maintainers add a matching section to the changelog, update any package version, and tag the tested commit with `vX.Y.Z`. The tag workflow runs the tests again before publishing the release notes.
