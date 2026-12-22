# 单目标全虚空间 XMS-CASPT2 的 CPU 实现

`xms-cpu` 在固定的 CASSCF 轨道上重新求 CI，接着算 XMS 能量或一个态的解析梯度。入口为 [driver.cc](../../tools/xms_cpu/driver.cc)。它与普通 `BAGEL` 分开构建，安装库、SMITH 生成任务和原有梯度入口继续可用。常规调用使用固定算法。对照和核验都由同一程序完成，无需实验环境变量。

**历史测量的范围**　2026-12-22 的 14 组 IKKEM 对照中，单帧能量的加速中位数为 1.72 倍，能量加一个梯度为 1.99 倍。两边共用同一份收敛参考，计时包括固定轨道 CI。含首次 RHF 与 CASSCF 的 13 组估算中位数为 1.50 倍。上述数值来自历史研究程序，发布分支的固定实现另做小体系复核。普通 `BAGEL` 和从头计算 2TPE 的耗时不能据此推算。

## 一帧中的数据复用

1. **RI 积分。** 设 $B_i$ 表示虚轨道块 $i$ 上的闭壳层–虚轨道三中心因子。实轨道有 $V_{ij}=B_i^T B_j=V_{ji}^T$。按实际尾块宽度缓存 $i\le j$，$N$ 块最多构建 $N(N+1)/2$ 个独立积。Pass 1、2 和梯度 Pass 3 共享同一份积分。反向贡献仍须计算，特别是 $D_{vv}$ 的两条独立虚指标。缓存只认同一份 $B$，不跨几何复用振幅。[积分缓存](../../tools/xms_cpu/xr_gram.h)的上限为 6144 MiB，受任务账本约束，未命中时重新收缩。
2. **T 和 Λ 的搜索方向。** 把显式保留的七个分区记作 $R$，消去 AIBJ 的对角块 $U$ 后，完整作用为 $S=A_R-XU^{-1}Y$。以 $P=\mathrm{diag}(d_R^2+\eta^2)$ 预处理残差 $r$，先算 $q_0=-P^{-1}r$，再取 $q_1=q_0-P^{-1}(r+A_Rq_0)$。这一次廉价修正避开反复扫描 AIBJ。进入迭代空间的向量对仍为 $(q_1,Sq_1)$。Λ 的小右端按范数缩放并恢复原尺度。核验模式用原完整算子复算残差。[残差与分块](../../tools/xms_cpu/cpu_residual.h.patch)和[迭代驱动](../../tools/xms_cpu/CASPT2.cc.patch)分别处理这两个环节。
3. **梯度。** Pass 3 用条带收缩恢复反向块。Y4 和 D11 使用分块矩阵乘，辅助基梯度只在消费者读取对称和时重用 $R-F$。若 $Q=RH^T-HF^T$，取 $Q'=(R-F)H^T$，差 $HF^T-FH^T$ 为反对称矩阵，故 $Q'+Q'^T=Q+Q^T$。保留两种 CI 导数调度及积分核验，实际选择取决于线程和维数。
4. **Z 响应。** 一次单目标 Z 求解内，固定 AO 三中心矩阵 $A_P$ 和占据权重 $W_P$，每次试探向量 $x$ 只更新 $2\sum_P(A_P x)W_P$。首次命中与直接收缩交叉检查，退出时以未缓存的完整作用验证轨道与 CI 真残差。该策略减少每步工作。历史常规组的 Z 步数两边都是 667，累计时间由 367.22 秒降到 100.85 秒。[直接收缩和半变换](CASSCF_DIRECT_DF.md)与[参考态白化缓存](Q_CACHE.md)另有说明。

## 构建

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

[准备程序](../../tools/xms_cpu/prepare.py)在独立目录复制源文件，通过 `git apply --no-index` 应用 [C++ 变更](../../tools/xms_cpu/)，并按 [清单](../../tools/xms_cpu/sources.json)校验修改前后的 SHA-256。两个残差上下文各从同一上游头文件展开，分别服务于迭代和 Pass 3。若源文件发生变更，需逐项复核补丁与结果，不能只更新哈希。选择器的构造函数适配也只在构建目录进行。

## 复核与单次运行

运行前确保系统可加载安装的共享库。线程示例仅使用 OpenMP。

```bash
export OMP_NUM_THREADS=3 OMP_STACKSIZE=512M OMP_DYNAMIC=FALSE
export OMP_PLACES=cores OMP_PROC_BIND=close
python3 -B tools/xms_cpu/test_replay.py "$exe" "$work/fulvene"
python3 -B tools/xms_cpu/test_replay.py "$exe" "$work/nitro" --case nitro
```

脚本生成原生 CSF 表，计算一次收敛参考，用同一份轨道运行能量和 S₁ 梯度的原算法、固定算法及独立核验。每次输出写到新的子目录。日常使用同一几何时，只需在空目录中准备 CSF 表和参考一次。以下从仓库根目录执行。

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

- [六个分子的输入](../../examples/xms_cpu/)覆盖实数单重态、单进程、原生 CSF、冻结核、虚移、全虚空间 SS-SR 和单目标梯度。以 JSON 内的 `nelec`、`nact` 和 `csf_table` 生成对应表。NACME、多目标和动态轨道优化继续使用原有入口。
- AO 三角缓存上限为 7168 MiB。Z 的原始 AO 与权重另外需要约 $8q(n^2+m^2)$ 字节，其中 $m$ 含闭壳和活性列，另有核验临时量。此版需要可用的直接 Z 路径与任务账本，显式 Z 内存上限、强制半变换或余额不足时拒绝启用该缓存。它不会自动更改活性空间、截断虚轨道或放宽阈值。
- 复现性门槛采用能量最大差低于 $10^{-9}$ Eh，梯度最大分量差低于 $10^{-8}$ Eh/bohr。历史两套主协议各有 13/14 组通过，TPE 778 为例外。这里保留原梯度公式。程序间一致性与能量有限差分的绝对误差需要分别验证。

## 2026-12-23 本地复核

从暂存文件独立导出源码，重新生成、编译八个计算与驱动单元及三个轨道选择器单元。链接已有的 CPU 共享库和用同版头文件重编的六个配套对象。未重编整个 BAGEL 库。运行进程仅保留系统路径、用户目录和上述 OpenMP 设置，未注入调优变量。下表为一次三线程复核中固定模式相对 `--reference` 的最大绝对差，Z 列为固定模式的轨道 RMS 与缩放 CI RMS 之和。

| 同一几何、固定参考 | 纯能量 ΔE / Eh | 含梯度 ΔE / Eh | 最大 Δg / (Eh/bohr) | Z 真残差 | 缓存命中次数 |
|---|---:|---:|---:|---:|---:|
| 富烯 cc-pVDZ，SA3-CAS(6,6) | 1.59e−12 | 1.14e−13 | 6.71e−12 | 6.28e−13 | 46 |
| 硝基甲烷 aug-cc-pVDZ，SA5-CAS(10,7) | 9.38e−13 | 4.83e−13 | 3.05e−11 | 5.84e−13 | 73 |

两组的固定 CI 与 Z 阈值均为 $10^{-12}$，SMITH 输入阈值为 $10^{-10}$。两组的首次直接 Z 作用对照最大差均为零。`--verify` 下能量及梯度对照也通过，重算了全部 T、Λ 方程的原算子残差。这里的对照仅覆盖这两个小体系，不能代替全套性能复测。
