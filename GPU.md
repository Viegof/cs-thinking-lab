# 单卡实验手册

每个项目交一份真实 GPU 实验。基础题可以脱机写，GPU 关卡在 NVIDIA 单卡 Linux 服务器上验收。只需要 PyTorch，默认使用 FP32。无需下载模型、配置集群或写 CUDA C++。

## 拉取与预检

```sh
git clone -b curriculum/five-projects https://github.com/Viegof/cs-thinking-lab.git
cd cs-thinking-lab
python3 check.py
nvidia-smi
```

已有 CUDA 版 PyTorch 的环境可以直接使用。否则创建独立虚拟环境，按 [PyTorch 官方选择器](https://pytorch.org/get-started/locally/) 选择兼容服务器驱动的 CUDA 版本，执行给出的安装命令。服务器上用对应解释器运行下列命令。

```sh
python3 gpu.py
python3 gpu.py 1
```

第一条检测设备、运行小矩阵运算并打印计时记录。第二条检查学生接口的两个微型数值样例，数字可换成 2–5。未实现时返回 TODO。GPU 不可用会退出，不会悄悄改在 CPU 上运行。启动时避免在 starter.py 顶层导入 torch，以便本机仍能运行 CPU 测试。把依赖导入放在需要它的函数或独立模块中。

| 关卡 | 接口 | 必须另外验证 |
|---|---|---|
| [P1 F](p1/README.md) | align_gpu | 梯度、跨样本独立性、长宽变化 |
| [P2 D](p2/README.md) | score_gpu | 候选排序、整次求解时间 |
| [P3 D](p3/README.md) | chain_gpu | 全部梯度、显存和重算次数 |
| [P4 D](p4/README.md) | attention_gpu | 非整块、不同序列长度、显存 |
| [P5 D](p5/README.md) | retrieve_gpu | 索引成本、排名、召回率 |

## 一次可复现的测量

1. 运行前写下预期，固定种子、数据和精度，注明 GPU、驱动、PyTorch、CUDA 版本，记录是否与他人共享设备。小样本先通过独立参考，再扩展规模。预先定义误差容限，拒绝非有限值。并列与近似并列单独记录。
2. 在根目录的实验脚本中使用下方工具。run_once 是你自己提供的无参调用，返回本轮结果。函数负责同步，记录每轮墙钟时间和 PyTorch 活跃分配峰值增量。不要在计时区间打印、生成随机数据或保存历史输出。

```python
from gpu import measure
import json

record = measure(run_once, warmup=3, repeats=10)
print(json.dumps(record))
```

3. 同一输入分别测设备常驻和端到端版本。端到端要注明是否包含输入传输、输出取回和预处理。CPU 对照单独用 perf_counter 计时。同步原则参考 [PyTorch CUDA 说明](https://docs.pytorch.org/docs/stable/notes/cuda.html)。极短操作可在一次调用中重复固定次数，按次数换算。
4. 每种配置用独立进程或清理前一轮引用。峰值增量相对于预热后的活跃分配，不含常驻输入和预建索引，另报这些字节数。运行时若显存不足，记录失败尺寸，再等比例缩小对照组并注明。不得把不同规模直接作为加速比。
5. 保存原始 JSON 或 CSV、配置、命令、提交号和一张能反驳自己预测的图。报告中位数和波动范围。解释结果的适用条件。没有加速也能得满分。

## 评分口径

每项 GPU 关卡按该关分值的 30% 评正确性与独立对照，30% 评测量公平性，20% 评复现材料，20% 评解释和反例。只有样例通过或只完成 CPU 实验，均不能算完成 GPU 关卡。个人实验数据保存在 runs/ 或私有仓库，勿公开服务器凭据。
