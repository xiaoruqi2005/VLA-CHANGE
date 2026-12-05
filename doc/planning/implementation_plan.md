# 任务相关变化感知 VLA 毕设实操推进计划

## 一 当前阶段的唯一主目标

现阶段先不训练 LoRA、Adapter、DINO-WM，也不同时实现全部变化类型。首个里程碑是：

> 在服务器上稳定运行一个 Frozen VLA 的 LIBERO 任务，保存一次执行中快照和旧 Action Chunk 后缀，注入一次目标位移，从同一变化后状态完成旧动作回放与 Frozen VLA Re-query，并得到可检查的视频和结构化日志。

这个里程碑完成后，才开始批量数据生成和 Valid/Invalid 模型训练。这样可以尽早发现 VLA 权重、LIBERO、状态恢复、动作接口和服务器环境中的实际问题。

## 二 服务器和存储策略

### 2.1 首轮固定使用 H100 节点

建议优先固定 `h100-ksy-01`：

- Ubuntu 22.04，CUDA 12.8；
- `/home` 和 `/DATA/disk0` 可由 login-server 挂载；
- 相比 H200 节点的 Alibaba Cloud Linux 和 CUDA 13.0，常见机器人学习依赖更容易兼容；
- H100 按 1.0 倍计费，H200 按 1.2 倍计费。

在环境完全复现之前不要频繁跨节点。各节点的 `/DATA/disk0` 互不相通，同一个路径在不同节点上不是同一份数据。

### 2.2 目录分工

```text
/home/xiaoruqi/
├── miniconda3/                 Miniconda 本体
├── .ssh/                       SSH 配置和密钥
└── 少量用户配置文件            不放模型、数据集和大日志

/DATA/disk0/xiaoruqi/           H100 节点本地高速大容量空间
├── models/                     VLA 权重、视觉编码器权重
├── datasets/                   LIBERO 数据、生成的 rollout
├── checkpoints/                训练 checkpoint
├── caches/                     pip、conda、HF、JAX、编译缓存
├── tmp/                        临时解压和中间文件
└── runs/                       大型视频、特征和批量实验输出

/DATA/sync/xiaoruqi/            跨节点同步，2TB 配额
├── projects/vla-change/        Git 科研代码
├── configs/                    实验配置
├── scripts/                    Slurm 和数据处理脚本
├── metadata/                   数据索引和小型 JSON/CSV
├── results/                    汇总指标、图表和精选视频
├── notes/                      实验日志
└── env/                        environment.yml、锁定文件，不放 Conda 环境本体
```

`/DATA/sync` 适合代码、小型结果和备份，不建议直接在其中存放正在高频读写的数据集、Conda 环境或大量碎文件。大型可重建数据放 H100 的 `/DATA/disk0/xiaoruqi`，关键元数据与汇总结果定期复制到 `/DATA/sync/xiaoruqi`。

### 2.3 缓存设置

指南已经将部分缓存指向 `/DATA/disk0/$USER/.cache`。为了让项目结构更清楚，可以在项目启动脚本中统一设置：

```bash
export XDG_CACHE_HOME=/DATA/disk0/xiaoruqi/caches/xdg
export PIP_CACHE_DIR=/DATA/disk0/xiaoruqi/caches/pip
export HF_HOME=/DATA/disk0/xiaoruqi/caches/huggingface
export TMPDIR=/DATA/disk0/xiaoruqi/tmp
export WANDB_DIR=/DATA/disk0/xiaoruqi/runs/wandb
export MUJOCO_GL=egl
```

不要将缓存写进 `/home/xiaoruqi`，系统盘只有 50GB 配额。

## 三 第一次登录和资源检查

### 3.1 本机 SSH 配置

在 Windows 的 `%USERPROFILE%\.ssh\config` 中配置指南给出的 login-server 和计算节点信息，将用户名填写为 `xiaoruqi`。密码不要写入代码、配置仓库或聊天记录。

连接后先在 login-server 执行：

```bash
whoami
hostname
myquota
resources
df -h /home/xiaoruqi /DATA/disk0 /DATA/sync
```

login-server 只用于查看资源、编辑小文件、提交任务和查看日志。不要在其上安装大型环境、编译 MuJoCo、解压数据、运行仿真或训练。

### 3.2 第一次申请交互式 H100

先申请 4 小时用于环境检查：

```bash
srun -p h100 -w h100-ksy-01 \
  --gres=gpu:h100:1 \
  --cpus-per-task=8 \
  --mem=64G \
  --time=04:00:00 \
  --pty /bin/bash
```

进入计算节点后检查：

```bash
hostname
nvidia-smi
echo "$CUDA_HOME"
echo "$HF_HOME"
df -h /home/xiaoruqi /DATA/disk0 /DATA/sync
```

只有看到主机名为 `h100-ksy-01` 且 `nvidia-smi` 正常后，才进行环境安装。

## 四 初始化目录和版本管理

在 H100 作业内创建目录：

```bash
mkdir -p /DATA/disk0/xiaoruqi/{models,datasets,checkpoints,caches,tmp,runs}
mkdir -p /DATA/sync/xiaoruqi/{projects,configs,scripts,metadata,results,notes,env}
mkdir -p /DATA/sync/xiaoruqi/projects/vla-change
chmod 700 /DATA/disk0/xiaoruqi /DATA/sync/xiaoruqi
```

科研代码放在：

```text
/DATA/sync/xiaoruqi/projects/vla-change
```

建议从第一天使用 Git。仓库至少包含：

```text
vla-change/
├── AGENTS.md
├── README.md
├── configs/
├── scripts/
│   ├── slurm/
│   ├── setup/
│   ├── eval/
│   └── data/
├── src/
├── tests/
├── metadata/
├── results/
└── notes/
```

仓库中只保存代码、配置和小型元数据。`.gitignore` 排除模型、数据集、视频、缓存、checkpoint、密钥和日志。

第一天建立 `notes/experiment_log.md`，每次实验记录：

- 日期、目标和结论；
- Git commit；
- 环境锁定文件；
- Slurm job ID 和节点；
- 模型与 checkpoint；
- 配置文件；
- 随机种子；
- 输出路径；
- 峰值显存和运行时间；
- 报错及解决方法。

## 五 安装 Miniconda 和项目环境

### 5.1 安装原则

按照你的规划，将 Miniconda 安装到：

```text
/home/xiaoruqi/miniconda3
```

安装操作应在 H100 的交互作业内执行。h100 节点已有管理员设置的网络转发，不要自行安装或启动代理工具，也不要覆盖现有代理环境变量。

使用指南提供的清华镜像下载安装脚本。安装完成后先创建一个独立环境，例如 `vla-change`。不要直接在 `base` 环境安装项目依赖。

### 5.2 防止系统盘超限

Miniconda 本体可以放在 `/home`，但包缓存和临时文件应放到数据盘。可以设置：

```bash
conda config --add pkgs_dirs /DATA/disk0/xiaoruqi/caches/conda/pkgs
pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

环境安装后保存：

```bash
conda env export --from-history > /DATA/sync/xiaoruqi/env/vla-change-history.yml
python -m pip freeze > /DATA/sync/xiaoruqi/env/vla-change-pip-freeze.txt
```

不要仅保留一个无法复现的手工环境。

### 5.3 依赖安装顺序

不要一次性安装所有计划模块。按以下顺序逐层验证：

1. Python、Git、编译工具基础检查；
2. JAX 或 PyTorch 与 H100 GPU 检查；
3. MuJoCo 无界面 EGL 渲染；
4. LIBERO 环境和一个专家演示；
5. 选定 Frozen VLA 的官方 LIBERO 推理环境；
6. 视频和结构化日志依赖；
7. 后续才安装训练、LoRA、DINO-WM 依赖。

每完成一层都运行最小测试并提交环境记录，出现问题时可以定位到具体层。

## 六 先确定 VLA 基座

不要同时部署多个模型。选择标准：

- 有官方或可靠的 LIBERO 接口；
- 有可获得的 LIBERO 适配 checkpoint；
- 能取得 Action Chunk 或至少记录模型实际输出动作；
- 后续能进行 PEFT；
- 单张 H100 可以完成推理和计划中的训练。

建议优先尝试 openpi 官方提供的 π0.5-LIBERO 适配 checkpoint，并保留 OpenVLA-OFT 作为工程备用。需要注意：

- 预训练 base 权重与 LIBERO-finetuned 权重不是同一个概念；
- 第一阶段需要一个在正常 LIBERO 任务上能够稳定成功的基座；
- 若 π0.5 的 JAX 环境或 LoRA 接口工程成本过高，可以用更容易训练的 OFT 完成完整方法，π0.5 只做诊断对照；
- 在实际运行前不要假定固定的动作维数、预测长度或执行长度，应从代码和配置中记录真实值。

## 七 第一个可运行里程碑 Frozen VLA 基线

### 7.1 单任务烟雾测试

目标：完成一次任务重置、策略推理、动作执行和视频保存。

通过条件：

- 任务能启动；
- 摄像头图像和机器人状态维度正确；
- VLA 输出动作能够被 LIBERO 接收；
- 无图形界面运行时 EGL 正常；
- 视频、逐步动作和成功标志可以保存；
- 日志中记录预测长度 `H`、每轮执行长度 `K`、动作频率和推理时间。

### 7.2 基线稳定性

先执行 10 个回合排错，稳定后执行 20 至 50 个回合。固定：

- task ID；
- 初始布局 seed；
- 策略随机 seed；
- 相机与图像预处理；
- VLA checkpoint；
- `H`、`K` 和 flow/diffusion 采样设置；
- 最大控制步数。

只有正常条件下成功率足够且失败原因可解释，才进入扰动实验。否则先解决基座问题。

### 7.3 产出

```text
results/baseline_summary.json
metadata/baseline_episodes.jsonl
results/videos/baseline_success_*.mp4
results/videos/baseline_failure_*.mp4
notes/baseline_findings.md
```

大型原始视频放 `/DATA/disk0/xiaoruqi/runs`，`/DATA/sync` 只保留精选视频和汇总。

## 八 第二个里程碑 快照和旧动作回放

### 8.1 保存内容

在抓取前的一个可解释阶段保存：

- MuJoCo/LIBERO 完整状态；
- 环境随机状态；
- 当前和前一观测；
- 当前指令；
- 机器人本体状态；
- VLA 当前 Action Chunk；
- 已执行位置和未执行后缀；
- 策略随机状态或采样 seed；
- 当前任务成功谓词和阶段信息。

### 8.2 复现测试

从同一个快照执行同一个旧动作后缀两次，比较：

- 末端轨迹；
- 物体位姿；
- 抓持状态；
- 最终成功结果。

若重复结果不一致，先修复状态恢复或随机性，不要继续生成标签。

### 8.3 产出

- 一个可恢复的母快照；
- 两次一致的无扰动回放；
- 旧 Action Chunk 后缀日志；
- 快照恢复误差报告。

## 九 第三个里程碑 单一目标位移扰动

第一种变化只做抓取前目标物体平面位移。先扫描 2、5、10cm，但每次只改变一个因素。

流程：

1. 恢复母快照；
2. 移动目标物体；
3. 等待固定 settling 时间；
4. 检查穿透、越界、碰撞和目标可达性；
5. 重新渲染变化后观测；
6. 执行旧动作后缀，期间不允许新策略补救；
7. 记录阶段进展、空抓、碰撞、抓持和最终结果；
8. 恢复同一变化后状态；
9. 清空旧队列并 Re-query Frozen VLA；
10. 记录 Re-query 是否成功。

首先完成 20 个独立母快照的小样本审计，不急于批量生成上千条数据。

建议标签：

- `valid`：旧动作仍有明确定义的正确进展，且统一后续策略可完成任务；
- `invalid`：旧动作导致空抓、错误交互、碰撞或明确破坏任务；
- `unknown`：尚未到分叉点、结果不稳定或当前规则无法判定。

同时独立记录 `frozen_requery_success`，不要将它混入 Validity 标签。

## 十 后续扰动加入顺序

目标位移管线稳定后，按以下顺序扩展：

1. **无关物体位移**：确认它不遮挡目标、不阻塞路径，否则不算无关变化；
2. **接收区位移**：优先在抓取后、放置前注入；
3. **轻度视觉遮挡**：先做目标仍可辨识的 10% 至 30% 遮挡；
4. **显式指令目标切换**：不训练检测器，收到新指令后直接 Re-query；
5. **不同注入阶段**：接近早期、抓取前和运输阶段。

不要在首轮纳入完全遮挡、复杂碰撞、物体形变、多次扰动或长时序任务。

## 十一 Validity 模型训练计划

### 11.1 数据划分

先按母轨迹、布局 seed 或母快照划分训练、验证和测试，再生成各扰动分支。禁止将同一母快照的兄弟分支分到不同集合。

### 11.2 第一组模型

按复杂度递增训练：

1. 位移或视觉差阈值规则；
2. 仅变化前后视觉特征的 MLP；
3. 视觉 + 当前指令 + 阶段；
4. 视觉 + 指令 + 阶段 + 机器人状态 + 旧动作后缀。

VLA 主干冻结，只训练动作编码器、融合网络和 Validity 分类头。首轮使用加权二元交叉熵即可，不急于加入对比学习。

### 11.3 离线指标

- Macro-F1；
- AUROC；
- Valid 和 Invalid 各自召回率；
- False Preserve Rate；
- Unnecessary Re-query Rate；
- 按扰动类型、幅度和阶段分组结果。

分类通过后再接入闭环，不以训练集准确率作为完成标准。

## 十二 初步闭环实验

比较：

- Always-Preserve；
- Always-Re-query；
- 固定短 `K` 的高频重算；
- 变化类型规则路由；
- 视觉差阈值；
- 学习到的 Validity + Frozen Re-query。

闭环指标：

- 正常、无关变化、关键变化下的任务成功率；
- Frozen Re-query 成功和失败子集；
- VLA 调用次数；
- 控制步数；
- 有效响应延迟；
- 推理总时间。

初步阶段完成后形成一个明确决策：

- 若 Re-query 已能恢复大部分扰动，研究重点转向选择性判断、执行频率和成本；
- 若 Re-query 在大量可行条件下失败，进入扰动纠正轨迹生成与 PEFT；
- 若快照、动作接口或任务本身不稳定，先收缩任务并修复实验基础。

## 十三 第二阶段 LoRA Adapter 的启动条件

只针对满足以下条件的样本生成纠正动作：

```text
old_action_validity = invalid
frozen_requery_success = false
变化后任务经过静态专家或规划器验证仍可完成
```

纠正轨迹来源优先级：

1. 对象中心轨迹重定向；
2. 脚本化抓放专家或运动规划器；
3. MimicGen 式子任务迁移；
4. 多次采样 VLA 或更强策略并筛选成功轨迹；
5. 少量人工遥操作。

训练顺序：

1. 普通 LoRA + 正常及扰动成功轨迹；
2. LoRA + Validity 辅助损失；
3. Change-conditioned Adapter/LoRA；
4. 有余力再加入受限 Modify、DINO-WM 或动态路由。

## 十四 Slurm 使用方式

### 14.1 调试任务

环境安装、单回合调试和可视化排错使用短时 `srun`。开始时申请 1 张 GPU、8 个 CPU、64GB 内存即可，实测后再调整。

### 14.2 批量任务

超过 30 分钟、需要无人值守或需要重复实验的任务使用 `sbatch`。示例模板：

```bash
#!/bin/bash
#SBATCH --job-name=1202_libero_smoke
#SBATCH -p h100
#SBATCH -w h100-ksy-01
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/DATA/sync/xiaoruqi/projects/vla-change/logs/%x_%j.out
#SBATCH --error=/DATA/sync/xiaoruqi/projects/vla-change/logs/%x_%j.err

set -euo pipefail
source /home/xiaoruqi/miniconda3/bin/activate
conda activate vla-change

export XDG_CACHE_HOME=/DATA/disk0/xiaoruqi/caches/xdg
export PIP_CACHE_DIR=/DATA/disk0/xiaoruqi/caches/pip
export HF_HOME=/DATA/disk0/xiaoruqi/caches/huggingface
export TMPDIR=/DATA/disk0/xiaoruqi/tmp
export MUJOCO_GL=egl

cd /DATA/sync/xiaoruqi/projects/vla-change
srun python -m src.eval.smoke_test --config configs/libero_smoke.yaml
```

任务脚本应在提交前创建日志目录。长任务必须定期保存 checkpoint，并能从 checkpoint 恢复，因为学生任务可能被 Requeue。

### 14.3 配额管理

- 每次提交前用 `resources` 查看剩余资源；
- 定期用 `myquota` 查看卡时和 CPU 时；
- 调试任务不要申请多张 GPU；
- 不要为了排队优先级申请远超实际需要的 CPU、内存和运行时长；
- 每次先跑 1 至 5 个 episode 的 smoke test，再提交正式批量任务。

## 十五 未来四周执行表

### 第 1 周 服务器与基座

- 完成 SSH、目录、Miniconda 和 Git；
- 确认 H100 上 GPU 框架、MuJoCo EGL、LIBERO；
- 下载一个基座 checkpoint；
- 跑通一个任务和视频保存；
- 完成 10 回合排错与基础资源测量。

**验收物：**环境锁定文件、smoke-test job、一个成功视频、动作接口记录、显存和耗时记录。

### 第 2 周 快照与目标位移

- 保存和恢复完整状态；
- 保存旧动作后缀；
- 验证无扰动重复回放；
- 实现 2/5/10cm 目标位移；
- 完成 20 个母快照审计。

**验收物：**快照恢复报告、变化前后视频、结构化 JSONL、首批 Valid/Invalid/Unknown。

### 第 3 周 扩展分支与 Frozen Re-query

- 增加无关物体位移和轻度遮挡；
- 对 Invalid 分支执行 Frozen Re-query；
- 测静态变化后状态的基座能力；
- 完成数据划分和标签统计。

**验收物：**扰动合法率、旧动作失效率、Re-query 成功率、失败类型表。

### 第 4 周 Validity 模型与闭环

- 训练视觉差基线和完整输入模型；
- 完成离线指标与消融；
- 接入 Preserve/Re-query 路由；
- 与 Always-Preserve、Always-Re-query 和短 `K` 比较；
- 决定是否进入 LoRA 数据生成。

**验收物：**首张正式结果表、混淆矩阵、闭环成功率与成本、第二阶段决策记录。

## 十六 每次工作会话的固定流程

```text
1. 在 login-server 查看 myquota、resources 和 squeue
2. 更新代码并确认 Git 状态
3. 用短时 srun 跑最小测试
4. 检查输出路径、日志、视频和随机种子
5. 再提交 sbatch 批量任务
6. 任务结束后汇总 JSON/CSV，不凭终端印象下结论
7. 将小型结果、配置和日志同步到 /DATA/sync
8. 更新 experiment_log.md 和 Git commit
9. 清理无用临时文件与失败 checkpoint
```

## 十七 第一周不要做的事情

- 不同时安装 π0、π0.5、OFT、DINO-WM 和多个仿真平台；
- 不直接提交几天的训练任务；
- 不在 login-server 编译、解压或跑仿真；
- 不把模型和数据写进 `/home`；
- 不在 `/DATA/sync` 中创建高频读写的 Conda 环境和海量小文件；
- 不在快照复现通过前批量生成标签；
- 不在 Frozen VLA 正常基线不稳定时讨论方法提升；
- 不把旧动作失败直接等同于 Frozen VLA 缺少能力；
- 不将未真实执行验证的修正轨迹当作动作真值。

## 十八 今天就可以完成的任务

1. 配置 SSH 并登录 login-server；
2. 执行 `myquota`、`resources` 和磁盘检查；
3. 申请 4 小时 H100 交互作业；
4. 创建三类目录并设置权限；
5. 在 H100 作业内安装 Miniconda；
6. 创建 Git 仓库和实验日志；
7. 验证 GPU 框架最小算子；
8. 确定并记录首选 VLA 基座、权重来源和 LIBERO 任务；
9. 提交一个只验证 MuJoCo EGL 的短作业；
10. 保存环境锁定文件和第一天日志。

当天的完成标准不是“模型已经跑通”，而是服务器使用方式正确、目录不会失控、GPU 环境可以复现，并且下一次能够从同一记录继续工作。
