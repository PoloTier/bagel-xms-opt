# 固定参考的 CPU 对照数据

[技术文章](../XMS_CPU_ACCELERATION_CN.md)　·　[发布版构建与复核](../../dev/xms_cpu/XMS_CPU.md)

下面的数据来自 2026-12-22 的 IKKEM CPU 对照。同一配置的参考、核数、阈值和程序一致。每个算法均运行两遍。先对各自两次墙钟时间求均值，再对每个配置取 A/C。表中的中位数按配置等权。13/14 表示同一协议下，含梯度的 14 个配置中只有 13 个通过全部对照。TPE 778 的时间仍计入中位数。

| 文件 | 用途 |
|---|---|
| [常规组](../xms_recycle/teams/cases.csv)与[严格组](../xms_recycle/conf/cases.csv) | 分子、基组、活性空间、线程数、时间、迭代步数和逐组误差 |
| [常规配对](../xms_recycle/teams/comparisons.csv)与[严格配对](../xms_recycle/conf/comparisons.csv) | 对照复跑、跨算法与加速复跑的分量差 |
| [阈值敏感性](../xms_recycle/threshold_spread.csv) | 另行改变阈值及节点时的差异 |
| [删去整个 TPE 家族](sensitivity.csv) | 检查加速分布受单一分子的影响 |
| [积分](gram.csv)、[CI](ci.csv)、[梯度](gradients.csv) | 缓存计数、实际调度和驻点诊断。CI 表另列关闭态并行的对照组 |

在仓库根目录使用 Python 标准库重算八组汇总，重新生成三幅图。以下操作不依赖原始轨道或集群日志。完整实验记录、消融试验和额外的精度诊断保存在 `feat/xms-cpu-experiments` 的研究文档中。

```bash
article=docs/xms_opt/research/xms_cpu_article
out=$(mktemp -d)
python3 -B "$article/audit.py"
python3 -B "$article/figures.py" docs/xms_opt/research/xms_recycle "$out"
for plot in stages triangle transfer; do
  cmp "$article/$plot.svg" "$out/$plot.svg" || exit 1
done
```
