# XMS-CASPT2 CPU 历史资料索引

[AO 与 Z 稳定性](../dev/xms_cpu/XMS_CPU_STABILITY_CN.md)记录缓存和原方程验收。[半正则 CI 响应修正](../dev/xms_cpu/XMS_CPU_CI_RESPONSE_CN.md)记录后续代码变更、全分量差分和换秩对照。

查发布分支的实测请先读 [2026-12-23 IKKEM 复测](../dev/xms_cpu/XMS_CPU_VALIDATION_CN.md)。它对应 `abcb7db64`。下列更早的稳定性和版本对照使用了独立研究程序，不能代替该提交或后续版本的验收。

| 要查的问题 | 仓库内的记录 | 原报告名 |
|---|---|---|
| 怎样构建和运行单目标 CPU 程序 | [构建与适用范围](../dev/xms_cpu/XMS_CPU.md) | — |
| 固定轨道约两倍的收益从哪里来 | [12 月 22 日技术文章](XMS_CPU_ACCELERATION_CN.md)与[14 组配对数据](xms_cpu_article/README.md) | `XMS_CPU_article_CN`、`XMS_CPU_20261222` |
| 同一份轨道为什么会出现梯度差 | [旧程序的梯度复跑和冻结轨道旋转](history/STABILITY_CN.md) | `XMS-gradient-check`、`XMS-stable-force` |
| 原始上游、旧发布版和实验程序差多少 | [12 月 22 日版本对照](history/VERSIONS_CN.md) | `XMS-version-comparison` |
| 换秩、CI 响应和白化顺序如何影响数值差分 | [全虚空间差分与分项诊断](history/DERIVATIVES_CN.md) | `XMS-S1-full`、`XMS-gradient-study`、`XMS-overlap-study`、`XMS-response-CPU` |
| 发布分支是否复现，哪些配置超差或未完成 | [12 月 23 日复测](../dev/xms_cpu/XMS_CPU_VALIDATION_CN.md)与[逐项数据](../dev/xms_cpu/xms_cpu_validation/paired.csv)，含普通入口轨迹和 2TPE 容量边界 | `XMS-IKKEM` |

阅读时先看各页的版本和计时定义。历史版本对照计整个进程，12 月 23 日的纯能量列只计 XMS 阶段。各报告的字母代号只在各自数据内有效。相同输入的复跑差、不同公式的结果移动、解析梯度相对中心差分的偏差回答的是三个不同问题。

本目录保留可读正文、逐项数值和必要的失败记录。原报告的网页、PDF、工作簿、运行目录和压缩包不重复收录。早期逐步计时仅选取与稳定性直接相关的结果，虚空间截断和电子对筛选试验不计入全虚空间结论。
