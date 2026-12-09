# Point-SAM 运行与适配记录

2026-11-25。当前实现使用官方 ViT-L 权重，在本地 CPU 上推理，未在本项目数据上微调 Point-SAM。没有创建 AWS 实例、训练任务或其他付费资源；本次没有 AWS 费用。这里记录接口实现与可复现条件，性能结论由统一评测脚本另行产生。

## 当前有效输出

- `outputs/pointsam_interface_10_official_color`：按类别轮选、各类别 ID 排序选出的 10 个 seen-train 物体；37 个文本目标（各跑两种适配）、78 个点击实例；含模型加载共 10.15 秒。
- `outputs/pointsam_seen_val_55_official_color`：全部 55 个 seen-val 物体；239 个文本目标、460 个点击实例；含模型加载共 37.83 秒。
- CPU、float32、4 个 torch 线程、每物体 2048 个既有采样点、512 个分组、每组 64 点。未重新抽取表面点，不改变点序。
- 每个目录中 `predictions/mask/{text,click}` 和 `predictions/topk/{text,click}` 为统一评测输入。两个目录中的 click 预测相同，重复存放仅为兼容统一的双协议评测接口。
- 原始 logits、三个候选的预测质量分、被选候选编号、原始精确点击 xyz、坐标归一化参数保留在 `objects/<ID>/`。
- `write_prediction` 的 sidecar 绑定点数组、目标顺序、原提示、可见性及 prompt_version；后续验证读回所有 bundle。

早期 `pointsam_timing_one`、`pointsam_interface_10`、`pointsam_seen_val_55` 的缩放半径使用了点击坐标，可能让文本分支额外依赖 GT-assisted clicks，已停用。其后的 `*_geometry_only` 修正了坐标，但仍采用旧 demo 的 RGB [0,1] 约定；正式训练/评测配置使用 [-1,1]，因此也已停用。旧证据保留并附 `SUPERSEDED.json`，不按已见 IoU 选择保留哪种约定。

## 官方来源和权重

源码目录：`/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM`。

固定源码版本：`25f4fd9675479f3c951e830771595855ff7ed466`。

权重文件：`/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors`。

官方下载：[yuchen0187/Point-SAM/model.safetensors](https://huggingface.co/yuchen0187/Point-SAM/resolve/main/model.safetensors)。文件大小 1,244,245,632 bytes；SHA256：`bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`。使用 safetensors 严格检查键和形状加载，实测共 311,042,348 个参数。模型实例中的全部权重来自该文件，不另行下载 timm 预训练权重。

代码仓库标注 [MIT](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/LICENSE)，[HF 模型卡](https://huggingface.co/yuchen0187/Point-SAM)标注 Apache-2.0，应分别记录。

## 完整输入约定核对

1. **坐标**：仅用 `points.npy` 的算术均值作中心，除以采样点距该中心的最大欧氏距离，得到半径 1 的单位球。不是 bbox 中心，也没有乘 2。对应官方 [transforms.py L56–68](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/datasets/transforms.py#L56) 和 [eval_kitti.py L82–88](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/eval_kitti.py#L82)。官方训练先归一化较密点云再抽样，而本项目只提供固定 2048 点，故公式一致但支撑点集不完全相同。
2. **精确点击**：读取 `clicks.json` 的 `instances[*].per_view[*].clicks[*].xyz`，按 instance_id 与 `meta.instance_targets` 对应。保持原数量和位置，仅施加上述几何变换；绝不以 `point_index` 替代，也不裁剪或吸附。归一化中心和半径不取决于任何点击。点击可能稍出采样点的单位球；没有悄悄修正。若某坐标超出官方位置编码允许的 [-1,1] 立方体，应明确失败，而非使用 GT 改坐标。
3. **渲染 RGB → 点 RGB**：使用 `visibility_by_view.npy` 和相机 R/t/K，只在可见且在画面内的视角采样。投影公式与本项目 `preprocess.visibility.project` 相同，双线性取值使用像素中心 `xy-.5`，多视角求平均。外部 adapter 接收 RGB [0,1]；未见点填灰色 .5。此输入是本项目渲染图推导的颜色，并非原 mesh 顶点颜色。
4. **模型颜色**：backend 再执行 `(rgb01-.5)/.5`，得到 [-1,1]；未见灰色 .5 进入模型后为 0。正式依据是官方 [NormalizeColor L71–83](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/datasets/transforms.py#L71)、[训练配置 mean/std=.5](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/partnet.yaml#L9)、[验证配置](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/partnet_val.yaml#L9)及 [eval_kitti.py L73–79](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/eval_kitti.py#L73)。较旧的 [inference.py](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/inference.py) 和 demo 只有 `/255`，存在源码内部不一致；本次明确采用训练/正式评测约定，不通过比较验证 IoU 来选颜色范围。
5. **特征形状**：传给 `pc_encoder(coords,features)` 的 features 只有三维 RGB，不能再把 xyz 拼进去。官方 [KNNGrouper L103–120](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/common.py#L103) 已自动拼接局部相对 xyz 与 RGB，形成 PatchEmbed 所需 6 维。
6. **模型参数**：ViT 名称 `eva02_large_patch14_448`；PatchEmbed 6→512；编码器输出256；TwoWayTransformer depth2/embed256/head8/MLP2048；MaskEncoder256；MaskDecoder256。逐项核对了构造器参数顺序，和 [官方配置](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/model/default.yaml)相同。分组 512/64 来自 [README 推荐推理设置](https://github.com/zyc00/Point-SAM#evaluation-and-inference)，但配置文件实际写 1024/256；这是显式适配差异，严格权重加载不会检测出来。不能称完整复现官方配置或论文指标。

## 提示、候选与 GT 边界

- 点击协议：把原有正点击一次性传入，不额外从 GT 或错误区域采点。不调用官方 `PointCloudSAM.forward`，因为它内部使用 GT 生成后续提示。
- 文本 mask 适配：`raw_prompt_text_logit.npy` 虽然文件名含 logit，实际为 [0,1] 概率。先把不可见点设0，再裁到 [1e-4,1-1e-4]，变成 log-odds，送入官方 MaskEncoder；稀疏点提示为空。官方 [MaskEncoder](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/prompt_encoder.py#L69) 的第四通道确为原始 logit，没有内部二值化。这是真实软掩码接口，不是伪造占位。
- 不可见点在 mask 模式是约 -9.21 的负证据，**不是 unknown**；官方掩码编码器没有本项目的可见性通道，必须作为局限披露。
- 文本 top-k 适配：固定 k=4，仅在可见且分数>0的点中取分数最高者；并列按固定点序；全为空时输出空预测，不凭空加一个正提示。没有空间分散选择或答案参与选点。
- 目前所有模式均使用公开 `predict_masks` 默认的 `multimask_output=True`，产生 token1–3 对应的三个候选，只按预测 IoU argmax 选择。GT 不参与选掩码。
- 上述三候选策略是显式统一适配策略，不是官方逐次交互策略原样复现。官方 [forward L165–178](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/pc_sam.py#L165) 仅首次使用多 mask，后续使用 token0 单 mask；[decoder](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/mask_decoder.py#L83)会根据该开关切片。尤其 mask-only、多点 top-k 和一次性多个点击是本项目协议，不可宣传为官方交互评测复现。
- Point-SAM 本身没有在此接入语言编码器；两种文本适配使用同一已有文本提示分数。其预测不应被称为 Point-SAM 原生文本理解。
- 导出 sigmoid 分数到 float32；在接近0的 logit 边界处保留官方 `logits>0` 与统一评测 `prob>=.5` 的等价性。12个单元测试中包含该边界检查。
- 本推理程序从不读取 GT 数组，也禁止 test split。统一评测程序才读取 GT 计算指标；现有点击本身按课程既定 GT-assisted click 协议产生，不能宣称完全无需 GT 的数据生成。

## CPU 可移植实现与验证范围

官方安装使用 CUDA torkit3d 与 Apex；本机推理没有编译它们。portable 模式通过进程内显式模块替代提供 FPS 和 batch gather，保留原生 `torch.nn.LayerNorm`；没有修改官方源码文件。KNN 本来就是官方 torch.cdist/topk 实现。

FPS 是每次更新最小平方距离的贪心采样，初始索引0。官方固定子模块的 [CUDA kernel](https://github.com/Jiayuan-Gu/torkit3d/blob/235ecf60497271136f5552cb45bb7cf75ab1cb09/torkit3d/csrc/cuda/sample_farthest_points_kernel.cu)也从0开始。但 CUDA 对并列最大距离按线程/reduction树选点，torch.argmax 取全局第一个；**并列次序并不等价**。浮点精度和 fused LayerNorm 也可能带来差异，因此不能称 CUDA 数值复现。MPS 本机不可用，未验证 MPS 路径。

GT 自动采点会用到 Chamfer；本适配器的该入口主动抛错，以免误用。随机种子 torch=0，无推理增强、无 dropout、无随机再采样、无按性能挑物体。跨设备的近邻/FPS 并列结果仍不能靠 seed 保证相同。

已执行：严格加载权重；12个单元测试；10物体接口与55物体 seen-val 推理；逐 bundle 校验身份、点序和目标序、精确 xyz、几何归一化、predicted quality argmax。缓存 decoder 路径与同一 portable backend 中官方 `predict_masks` 的点击/掩码输出逐元素差为0；该检查只证明缓存路径一致，**不证明 CUDA 或全部预处理一致**，预处理另按上文逐项核对。

## 预训练数据重叠

官方论文和数据配置包含 PartNet、PartNet-Mobility、ShapeNet 等；训练对象清单尚未完整公开。因此本项目 PartNet/ShapeNet 对象可能在其预训练中出现。应表述为“官方预训练模型，无本项目微调”，不能宣称严格未见物体的 zero-shot 泛化。[论文](https://arxiv.org/abs/2406.17741)、[官方训练数据发布状态](https://github.com/zyc00/Point-SAM#release-schedule)。

## 本次环境与安装复现

现有 Python：`/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python`。没有修改该 venv 的依赖；新增依赖均安装到 `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps`，由 PYTHONPATH 优先加载。

实际版本：Python3.12.14、torch2.15.0、torchvision0.29.2、numpy2.3.5、scipy1.18.1、Pillow13.0.0、timm1.0.22、safetensors0.8.0、huggingface_hub0.36.0。`environment.json` 记录在有效10物体目录。

在具备上述基础 numpy/scipy/Pillow/torch 的现有环境中，隔离依赖的安装命令为：

```bash
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m pip install --target /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps --no-deps timm==1.0.22 torchvision==0.29.2 safetensors==0.8.0
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m pip install --target /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps huggingface_hub==0.36.0
```

源码和权重若缺失，分别 clone 官方仓库、checkout 固定 commit、从上述 HF 地址下载，并核对 SHA256。现有目录和权重已齐，不要重复覆盖证据。

在项目工作树目录运行10物体接口；输出目录必须不存在：

```bash
PYTHONPATH=src:/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps /Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m srepair.baselines.pointsam_predict --data data/v2_prompt_intermediate/bulk500/objects --out outputs/pointsam_interface_10_REPRO --source /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM --checkpoint /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors --portable --split train --limit 10
```

同一命令换 `--split val --limit 0 --out outputs/pointsam_seen_val_55_REPRO`，即运行全部 seen-val。程序没有 test 选项，不通过修改该入口访问 test。任何最终测试运行应另走团队冻结与运行记录流程。

统一验证评测示例；该步骤才会读 seen-val GT：

```bash
PYTHONPATH=src /Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m srepair.eval.evaluate --objects data/v2_prompt_intermediate/bulk500/objects --output outputs/pointsam_seen_val_eval_REPRO --allow-intermediate-prompts --protocol both --prediction pointsam_mask=outputs/pointsam_seen_val_55_official_color/predictions/mask --prediction pointsam_topk=outputs/pointsam_seen_val_55_official_color/predictions/topk
```

当前规模在CPU已足够跑通和评测，无需为此启动AWS。运行时间只覆盖 Point-SAM 取色/编码/解码及落盘，不包括上游2D提示生成，也不能直接外推到大场景或十万点。
