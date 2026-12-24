# 单目标全虚空间 XMS-CASPT2 的 CPU 实现

`xms-cpu` 在固定的 CASSCF 轨道上重新求 CI，接着算 XMS 能量或一个态的解析梯度。入口为 [driver.cc](../../../../tools/xms_cpu/driver.cc)。它与普通 `BAGEL` 分开构建，安装库、SMITH 生成任务和原有梯度入口继续可用。常规调用使用固定算法。对照和核验都由同一程序完成，无需实验环境变量。

**[CI 响应修正与独立差分](XMS_CPU_CI_RESPONSE_CN.md)**　独立驱动补齐半正则轨道约束对 CI 右端的贡献，并在全根投影时对右端做两遍正交化。默认、`--reference` 和 `--verify` 共用这一修正。硝基甲烷 N2-z 的偏差明显下降，N2-y 在跨越内部收缩截断时仍会出现跳变。

**[硝基甲烷 N2-y 换秩诊断](../../research/hh/XMS_CPU_RANK_CN.md)**　±600 微玻尔的差分主要受第 2 个 XMS 零阶根的 `hh` 第 43 个方向影响。报告分别检验硬截断产生的能量跳变和同秩时的子空间转动。

**[原始度量的 hh 投影导数](../../research/hh/XMS_CPU_PROJECTOR_CN.md)**　独立程序保留原能量泛函和重叠截断，补齐保留与舍弃空间之间的转动项。报告分别核验同秩解析梯度、降维白化精度、跨秩差分和收缩耗时。发布程序尚未启用。

**[相邻帧投影与 1e−10 阈值对照](../../research/hh/XMS_CPU_CONTINUATION_CN.md)**　硝基甲烷的两处局部台阶可通过延续同一收缩子空间消除。独立起点会影响分支选择。报告包括往返、加密采样和单分区的解析梯度核验。

**[hh 平滑后的解析核梯度](../../research/hh/XMS_CPU_HH_GRAD_CN.md)**　独立试验将[连续正则化与谱响应](../../research/hh/XMS_CPU_SMOOTH_CN.md)接入单目标梯度。硝基甲烷 S₁ 中心 21 个分量在 ±10 微玻尔下最大差分偏差 1.43e−7 Eh/bohr，固定轨道的配对耗时比中位数 1.008。S₃ 梯度对正则化宽度敏感，发布程序保持原模型。

**[AO 收缩与 Z 响应的稳定性](XMS_CPU_STABILITY_CN.md)**　在加入两遍正交化之前，同一组轨道下开关参考 Q 缓存，能量 14/14、梯度 13/14 达标。TPE 大基组仍超差。报告另列完整 Z 回代和独立能量差分。[历史资料索引](../../research/XMS_CPU_HISTORY_CN.md)汇总历次版本对照和数值诊断。

**[2026-12-23 IKKEM 复测](XMS_CPU_VALIDATION_CN.md)**　`abcb7db64` 在 14 个配置上与同程序 `--reference` 比较，纯 XMS 能量加速中位数 1.67 倍，固定轨道 CI、全部态能量与一个 S₁ 梯度合计 2.02 倍。两者都不计首次 RHF 与 CASSCF。常规同节点跨算法比较全部达标，跨版本、跨线程以及独立中心差分仍有偏差。报告单列普通 `BAGEL` 的 10 帧轨迹和 2TPE 冷启动。

[2026-12-22 技术文章](../../research/XMS_CPU_ACCELERATION_CN.md)使用早期研究程序，给出的对应中位数为 1.72 和 1.99 倍。含首次 RHF 与 CASSCF 的 13 组 1.50 倍为该文估算。

## 一帧中的数据复用

1. **RI 积分。** 设 $B_i$ 表示虚轨道块 $i$ 上的闭壳层–虚轨道三中心因子。实轨道有 $V_{ij}=B_i^T B_j=V_{ji}^T$。按实际尾块宽度缓存 $i\le j$，$N$ 块最多构建 $N(N+1)/2$ 个独立积。Pass 1、2 和梯度 Pass 3 共享同一份积分。反向贡献仍须计算，特别是 $D_{vv}$ 的两条独立虚指标。缓存只认同一份 $B$，不跨几何复用振幅。[积分缓存](../../../../tools/xms_cpu/xr_gram.h)的上限为 6144 MiB，受任务账本约束，未命中时重新收缩。
2. **T 和 Λ 的搜索方向。** 把显式保留的七个分区记作 $R$，消去 AIBJ 的对角块 $U$ 后，完整作用为 $S=A_R-XU^{-1}Y$。以 $P=\mathrm{diag}(d_R^2+\eta^2)$ 预处理残差 $r$，先算 $q_0=-P^{-1}r$，再取 $q_1=q_0-P^{-1}(r+A_Rq_0)$。这一次廉价修正避开反复扫描 AIBJ。进入迭代空间的向量对仍为 $(q_1,Sq_1)$。Λ 的小右端按范数缩放并恢复原尺度。核验模式用原完整算子复算残差。[残差与分块](../../../../tools/xms_cpu/cpu_residual.h.patch)和[迭代驱动](../../../../tools/xms_cpu/CASPT2.cc.patch)分别处理这两个环节。
3. **梯度。** Pass 3 用条带收缩恢复反向块。Y4 和 D11 使用分块矩阵乘，辅助基梯度只在消费者读取对称和时重用 $R-F$。若 $Q=RH^T-HF^T$，取 $Q'=(R-F)H^T$，差 $HF^T-FH^T$ 为反对称矩阵，故 $Q'+Q'^T=Q+Q^T$。保留两种 CI 导数调度及积分核验，实际选择取决于线程和维数。
4. **Z 响应。** 一次单目标 Z 求解内，固定 AO 三中心矩阵 $A_P$ 和占据权重 $W_P$，每次试探向量 $x$ 只更新 $2\sum_P(A_P x)W_P$。首次命中与直接收缩交叉检查，退出时以未缓存的完整作用验证轨道与 CI 真残差。该策略减少每步工作。历史常规组的 Z 步数两边都是 667，累计时间由 367.22 秒降到 100.85 秒。[直接收缩和半变换](../streaming/CASSCF_DIRECT_DF.md)与[参考态白化缓存](../streaming/Q_CACHE.md)另有说明。

## 构建

本次修改涉及公共库中的 `ao_panels.cc`、`fock.cc`、`mofile.cc`、`xms_memory_trace.cc` 和 `cpcasscf.cc`。构建独立驱动前先用相同版本的源码重建并安装公共库。只重新生成私有补丁会遗漏 Fock 库仑项、活性空间积分和参考态内存释放的更新。

在仓库根目录使用已开启 SMITH、OpenMP 和实数 DF 的同一套构建与已安装共享库。编译器、MPI、LP64 BLAS 和头文件需与共享库匹配。更换源版本后重新构建相关对象，尤其不要混用不同布局的 `GradientOptions`。轨道选择器使用固定版本的外部源码，只取 CPU 相关目录。

```bash
set -eu
work=$(mktemp -d)
fork=$work/selector
git init -q "$fork"
git -C "$fork" remote add origin https://github.com/whoswq/bagel-xms-opt.git
git -C "$fork" sparse-checkout set src/wfn/active_guess
git -C "$fork" fetch --depth=1 --filter=blob:none origin 6cb76406205ccc25468785f5ea242fefa6bdfd15
git -C "$fork" checkout --detach FETCH_HEAD
python3 -B tools/xms_cpu/prepare.py "$work/cpu"
make -C build/src -j2 -o Makefile -f Makefile -f "$PWD/tools/xms_cpu/cpu.mk" \
    CPU_DIR="$work/cpu" FORK="$fork" xms-cpu
exe=$work/cpu/xms-cpu
```

[准备程序](../../../../tools/xms_cpu/prepare.py)在独立目录复制源文件，通过 `git apply --no-index` 应用 [C++ 变更](../../../../tools/xms_cpu/)，并按 [清单](../../../../tools/xms_cpu/sources.json)校验修改前后的 SHA-256。两个残差上下文各从同一上游头文件展开，分别服务于迭代和 Pass 3。若源文件发生变更，需逐项复核补丁与结果，不能只更新哈希。选择器的构造函数适配也只在构建目录进行。

## 复核与单次运行

运行前确保系统可加载安装的共享库。线程示例仅使用 OpenMP。

```bash
export OMP_NUM_THREADS=3 OMP_STACKSIZE=512M OMP_DYNAMIC=FALSE
export OMP_PLACES=cores OMP_PROC_BIND=close
python3 -B tools/xms_cpu/test_replay.py "$exe" "$work/fulvene"
python3 -B tools/xms_cpu/test_replay.py "$exe" "$work/nitro" --case nitro
python3 -B tools/xms_cpu/test_ci_response.py "$exe" "$work/ci-response"
```

前两条回放命令分别生成原生 CSF 表，计算一次收敛参考，用同一份轨道运行能量和 S₁ 梯度的参考算法、固定算法及独立核验，并单独关闭参考 Q 缓存复算固定算法。三种模式共享数值稳定性修正。每次输出写到新的子目录。

[第三条命令](../../../../tools/xms_cpu/test_ci_response.py)检查硝基甲烷的顺序与分块 Z 求解，随后在 6 个位移几何上独立优化 RHF 和 CASSCF，用 S₁ 能量差分检查 N2-z 和 H6-z。核验模式会在标准错误流中输出 `XR_VERIFY_RANK`，列出各参考态和七个内收缩分区的维数、保留秩及最小保留本征值。该回归要求所取样点的秩与中心一致。

日常使用同一几何时，只需在空目录中准备 CSF 表和参考一次。以下从仓库根目录执行。

```bash
root=$PWD
mkdir "$work/one"
cd "$work/one"
inp="$root/examples/xms_cpu/fulvene.json"
python3 "$root/tools/csf_table/generate_bgcsf.py" --nelec 6 --norb 6 --out cas6-6.bgcsf
"$exe" seed "$inp"
"$exe" energy "$inp"
"$exe" force "$inp"
```

`force` 包含能量计算。只需要能量加梯度时可跳过单独的 `energy`。输出为 `PT2_ENERGY.out` 和 `FORCE_1.out`。同目录重跑会覆盖结果。用 `--reference` 或 `--verify` 放在 `energy`、`force` 前，可分别调用对照或复算模式。同一几何已有参考还可用 `import INPUT FRAME PREVIOUS_CAS` 导入，导入时核对轨道正交性和固定 CI 能量。换几何后需重新收敛参考。

## 适用范围

- [六个分子的输入](../../../../examples/xms_cpu/)覆盖实数单重态、单进程、原生 CSF、冻结核、虚移、全虚空间 SS-SR 和单目标梯度。以 JSON 内的 `nelec`、`nact` 和 `csf_table` 生成对应表。NACME、多目标和动态轨道优化继续使用原有入口。
- AO 三角缓存上限为 7168 MiB。Z 的原始 AO 与权重另外需要约 $8q(n^2+m^2)$ 字节，其中 $m$ 含闭壳和活性列，另有核验临时量。此版需要可用的直接 Z 路径与任务账本，显式 Z 内存上限、强制半变换或余额不足时拒绝启用该缓存。它不会自动更改活性空间、截断虚轨道或放宽阈值。
- [小体系复核脚本](../../../../tools/xms_cpu/test_replay.py)要求最大能量差低于 $10^{-9}$ Eh，梯度最大分量差低于 $10^{-8}$ Eh/bohr。两轮 IKKEM 配对报告均采用 $10^{-8}$ Eh 的能量通过线和 $10^{-8}$ Eh/bohr 的梯度通过线。程序间一致性与能量有限差分的绝对误差需要分别验证。

## 历史记录 · 修复前的 2026-12-23 本地复核

从暂存文件独立导出源码，重新生成、编译八个计算与驱动单元及三个轨道选择器单元。链接已有的 CPU 共享库和用同版头文件重编的六个配套对象。未重编整个 BAGEL 库。运行进程仅保留系统路径、用户目录和上述 OpenMP 设置，未注入调优变量。下表为一次三线程复核中固定模式相对 `--reference` 的最大绝对差，Z 列为固定模式的轨道 RMS 与缩放 CI RMS 之和。

| 同一几何、固定参考 | 纯能量 ΔE / Eh | 含梯度 ΔE / Eh | 最大 Δg / (Eh/bohr) | Z 真残差 | 缓存命中次数 |
|---|---:|---:|---:|---:|---:|
| 富烯 cc-pVDZ，SA3-CAS(6,6) | 1.59e−12 | 1.14e−13 | 6.71e−12 | 6.28e−13 | 46 |
| 硝基甲烷 aug-cc-pVDZ，SA5-CAS(10,7) | 9.38e−13 | 4.83e−13 | 3.05e−11 | 5.84e−13 | 73 |

两组的固定 CI 与 Z 阈值均为 $10^{-12}$，SMITH 输入阈值为 $10^{-10}$。两组的首次直接 Z 作用对照最大差均为零。`--verify` 下能量及梯度对照也通过，重算了全部 T、Λ 方程的原算子残差。上述本地记录未计入 [IKKEM 复测](XMS_CPU_VALIDATION_CN.md)。
