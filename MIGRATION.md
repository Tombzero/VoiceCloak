# VoiceCloak v1.1.0 迁移与部署

使用 Tesla T4 或其他 NVIDIA 云服务器时优先阅读 [GPU 一键部署与实测指南](T4.md)。专用部署包已包含资源，无需另传 assets.zip。下面介绍通用迁移方式。

建议先复核存档，再重跑一条，最后开始批量计算。所有命令从项目根目录执行，获取源码及建立 SSH 隧道的命令除外。全程使用 Python 3.12 的 64 位环境。

## 1. 准备文件

从当前电脑将下列文件通过受控渠道传到目标机器的同一目录。资源包含模型权重、语料和录音，请核对使用授权。只将源码推送到 GitHub。

| 文件 | 作用 |
|---|---|
| `VoiceCloak-v1.1.bundle` | Git 仓库，包含 main 和版本标签，适用于离线克隆 |
| `VoiceCloak-source-v1.1.zip` | 同一版本的源码快照，和 bundle 二选一即可 |
| `VoiceCloak-assets.zip` | 运行及试听所需资源，约 1.67 GB，内含 2,387 个文件 |
| `VoiceCloak-assets.sha256` | 传输后核对资源包 |

已有本地完整项目时，可在旧电脑执行 `python protocol.py pack ../VoiceCloak-assets.zip` 重新生成资源和外部校验文件。重新打包的整包哈希可能受文件时间影响，逐文件哈希由仓库内 `data/assets.json` 固定。

**获取源码**。在存放这些文件的上级工作目录，用下面的方式之一创建 VoiceCloak 文件夹。

```bash
git clone ./VoiceCloak-v1.1.bundle VoiceCloak
cd VoiceCloak
git switch --detach v1.1.0
```

也可以解压源码 ZIP 后进入其中的 VoiceCloak，或用 `git clone --branch v1.1.0 仓库地址 VoiceCloak` 后执行 `cd VoiceCloak`。这时 `../VoiceCloak-assets.zip` 应当存在。请用可信来源的代码与模型，避免执行来历不明的权重或脚本。

准备足够空间。压缩包和解压资源合计约 3.34 GB，之外还需 Python、依赖、安装缓存与结果空间。CUDA 安装建议预留至少 25 GB，另为每个全量任务预留 5 GB。只有源码时可以使用 `python app.py` 查看历史图表。

## 2. 创建隔离环境

### Windows PowerShell

安装 64 位 Python 3.12 和 Git。使用 NVIDIA 显卡时安装适配驱动，先用 `nvidia-smi` 检查。无需将旧电脑的 Python 目录拷贝过来。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
Get-FileHash ..\VoiceCloak-assets.zip -Algorithm SHA256
Get-Content ..\VoiceCloak-assets.sha256
```

核对两行中的哈希，大小写可忽略。若系统限制激活脚本，在当前 PowerShell 中执行 `$env:Path = "$PWD\.venv\Scripts;$env:Path"`，随后用 `python -c "import sys; print(sys.executable)"` 确认指向当前项目的 .venv。也可将以下命令中的 python 写成 `.\.venv\Scripts\python.exe`。

### Linux 工作站或服务器

准备 Python 3.12、venv、Git 与 libsndfile。以提供 Python 3.12 的 Ubuntu 为例，有管理员权限时可执行 `sudo apt install python3.12 python3.12-venv git libsndfile1`。无显示器时设置非图形绘图后端。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export MPLBACKEND=Agg
python -m pip install --upgrade pip
(cd .. && sha256sum -c VoiceCloak-assets.sha256)
```

### macOS

安装原生架构的 Python 3.12，按 Linux 的 venv 和激活命令操作。用 `shasum -a 256 ../VoiceCloak-assets.zip` 和校验文件对照。当前设备选择为 CUDA 或 CPU，Mac 使用 CPU。若硬件或系统没有配套 wheel，可将计算部署在 Linux GPU 服务器上，通过下文的隧道访问。

## 3. 安装计算依赖

以下三组命令**只选一组**。torch 与 torchaudio 的版本和设备类型需要一致。创建环境需要能访问依赖源。

**Windows / Linux，支持 CUDA 12.8 的 NVIDIA 环境**

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**Windows / Linux，CPU**

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

**macOS，CPU**

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0
```

然后在同一个已激活的环境执行下列命令。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys,torch,torchaudio; print(sys.executable,torch.__version__,torchaudio.__version__); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
python protocol.py install ../VoiceCloak-assets.zip
python -m unittest -v
python verify.py
```

安装脚本只读取清单中的资源，逐个核对 SHA-256，已安装且正确的文件自动跳过。预计看到 `2387 assets OK`、6 个测试通过、`verified 270 rows {'multi': 33}`。后续快速检查资源可运行 `python protocol.py verify`。

若服务器不能联网，在与目标机操作系统、架构、Python 和 CUDA 版本相同的联网机器上，分别将上面的 PyTorch 安装命令和 requirements 安装命令中的 `pip install` 换成 `pip download -d wheels`。传输整个 wheels 目录后运行 `python -m pip install --no-index --find-links wheels torch==2.8.0 torchaudio==2.8.0 -r requirements.txt`，再执行上述检查及资源安装。

## 4. 三步验收

**第一步，复核存档。** 此操作读取保存的参考与克隆音频，验证逐点扰动，并重新运行声纹与 NISQA 评分，跳过防护优化和克隆生成。

```bash
python verify.py --rescore
```

检查 `joint` 中 multi 为 33，`changed` 为 0。默认允许声纹、克隆音质和参考音质的最大绝对误差为 0.0001，联合判定必须一致。跨设备有数值差异时保留输出和环境信息，先排查模型版本、库版本及设备。不要用放宽容差替代排查。

**第二步，现场运行。** 在同一终端运行 `python app.py`，打开 http://127.0.0.1:8765 。选择「运行实验 → 单条复现 → #193 → 多样例频谱引导」，完成后点「查看结果」，确认四条音频都可播放。也可直接运行下列命令。

```bash
python run.py --job demo --mode one --index 193 --method multi
python verify.py --job demo --rescore
```

第一次运行需要加载模型和初始化依赖。查看 `runs/demo/scores.csv` 中 clean 和 multi 两行，检查峰值 ≤ 0.002。换一个任务名如 demo2 可独立重复。相同任务名用于续跑，会跳过已完成且哈希正确的样本。旧存档与新版确定性计算的生成结果可能有差异，跨设备也可能存在浮点差异。详情见[版本验收记录](docs/VERIFICATION.md)。

**第三步，批量实验。** 网页选择「验证集复现」或「全量实验」，后者需确认运行安排。下列命令分别对应重新生成 90 条配对路径、运行双语料 979 条配对，两种方法和无防护都保留。通常一次只启动一个任务。

```bash
python run.py --job study01 --mode study --method both --require-cuda
python run.py --job full01 --mode full --method both --require-cuda
```

`--method multi` 只计算改进方法和无防护，`paper` 为基线和无防护。`--require-cuda` 可以避免服务器在没识别显卡时误用 CPU。CPU 运行去掉该参数。验证集的首批 20 人种子为 12011、13007、14009，第二批 10 人为 18121、19121、20123。全量为每个配对 1 个种子 42，三组总计 2,937 条克隆。全量可能运行数天，建议先用同配置单条耗时估算。

## 5. 在服务器远程使用网页

在服务器上用 `tmux new -s voicecloak` 开会话，进入仓库并激活虚拟环境，执行 `python app.py --port 8765`。按 Ctrl+B 再按 D 离开会话，`tmux attach -t voicecloak` 可以返回。服务仅监听回环地址，无需开放公网端口。

在个人电脑新开终端，把 user 和 server 换成自己的用户名与主机名。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@server
```

保持隧道运行，在个人电脑访问 http://127.0.0.1:8765 。如本地端口已被占用，将第一个 8765 改为 8767，浏览器也使用 8767。网页没有账号系统，请在可信的独占环境使用。上传的录音会保存在运行服务的机器上。

## 6. 录音、暂停与数据迁移

- 网页「我的录音」接收 2–60 秒的单声道或双声道 WAV / FLAC，最大 25 MB。取正中 2 秒，请选择中间有清晰语音的音频。选择同性别的源配对。自定义录音没有六条独立注册样本，只报告音质、信噪比和扰动，声纹与联合率显示为横线。
- 命令行举例为 `python run.py --job mine --mode custom --audio my.wav --group F --index 193`。男性分组可用 `--group M --index 739`。
- 网页中点「暂停」并等待状态变为已暂停。命令行可按 Ctrl+C，或在另一终端执行 `python -c "from pathlib import Path; Path('runs/full01/STOP').touch()"`。进度以完整参考样本为单位，未完成样本将在恢复时重算。
- 再次执行原命令或点「继续运行」。每条完成后有独立 record.json，汇总表每 10 条、暂停或完成时更新。配置、模型清单、核心代码或环境变化时请换任务名。任务失败先查 `runs/任务名/run.log`（网页启动）或终端输出。
- 迁移已有结果时，先暂停，完整复制 `runs/任务名/` 到新机器的同一相对目录，保留 config.json、status.json、request.json、逐样本目录、CSV 和自定义输入。可直接查看已完成结果。完整任务可用 `python verify.py --job 任务名 --rescore` 复核。
- 发布源码时不要附带 `assets/`、`runs/`、虚拟环境和本机 `.local-runtime`。原电脑的启动器可以使用旁边归档中的已安装依赖，新机器使用自己的 .venv。若要在原电脑移走归档，请先按本说明建好独立环境并验收。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| 有图表但音频显示未安装 | 在当前仓库执行 `python protocol.py install ../VoiceCloak-assets.zip`，确认资源路径后刷新 |
| 资源缺失或内容不符 | 确认源码标签和资源包版本，核对外部 SHA-256，再运行安装命令 |
| 找不到 torch、torchaudio 或 DLL | 检查当前解释器路径与 `python -m pip check`，确认两个包来自相同设备索引 |
| 显卡不可用 | 检查 `nvidia-smi`、驱动、安装包类型和可见设备，使用 `--require-cuda` 检查 |
| 显存不足 | 关闭其他 GPU 任务，再用相同参数续跑；切换到 CPU 时另建任务 |
| 看板没有刚完成的结果 | 在任务记录点「查看结果」，或从看板顶部切换到相应任务 |
| 配置发生变化 | 保留旧结果，用新任务名运行，比较 config.json 中的代码、资源与环境记录 |
