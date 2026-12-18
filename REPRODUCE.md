# 复现指南

在解压后的仓库根目录运行。以下命令适用于 Windows PowerShell，建议使用较短的本地路径。参考主机为 Windows x64，CPython 3.12.10，CPU FP32。仅核算已存预测时不需要安装模型。

## 1　先判断要验证哪一层

```powershell
python --version
python -I -B -X utf8 verify.py
python -I -B -X utf8 test_verify.py
```

第一项检查文件摘要、匿名键、分组、预测覆盖与分数，并从 [reference/pred.jsonl](reference/pred.jsonl) 重算两张主表。第二项使用临时副本，测试坏摘要、路径越界、重复行、缺项、错误折、非有限值、预测与分数不一致等情况。在无法创建符号链接的系统上，对链接标记使用模拟。检查失败返回非零。

`CHECKSUMS.sha256` 校验包内列出的文件，不包括自身及解压后产生的文件。它可发现意外改动，无法证明作者身份。建议在执行代码前核对从独立渠道取得的整包 SHA-256。

## 2　安装固定环境

```powershell
python -I -B -m venv .venv
.\.venv\Scripts\python.exe -I -B -m pip --isolated --disable-pip-version-check install --only-binary=:all: --require-hashes -r requirements.txt
.\.venv\Scripts\python.exe -I -B -m pip check
```

[依赖清单](requirements.txt) 是 Windows x64、CPython 3.12 下 30 个发行包的哈希锁。使用其他系统或自行替换版本时，应另记环境和差异。离线安装可在 install 后加入 `--no-index --find-links D:\wheels`，前提是已另备全部匹配的 wheel 文件。建议预留数 GB 空间放置虚拟环境、模型、暂存文件及输出。

## 3　取得固定的视觉模型

联网获取与离线导入任选其一。下载前请阅读[来源及条款](THIRD_PARTY.md)。本地运行无须账号或 API 密钥。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 get_model.py
```

已有文件时，将配置和权重所在文件夹作为唯一参数，例如下列命令。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 get_model.py D:\models\garment-attributes
```

两个入口都只接受三个固定摘要的文件。上游为 [resoa/garment-attributes 指定版本](https://huggingface.co/resoa/garment-attributes/tree/46d1d8f60b2eed2e86b67a27591646ded05386f7)。`model/` 不随仓库分发。若模型无法取得，第一节的离线核算及交互图版仍可用。

## 4　完整复现

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py all --output runs/review-01
.\.venv\Scripts\python.exe -I -B -X utf8 verify.py --pred runs/review-01/l4/pred.jsonl
```

也可分开运行。下列两个命令与全流程共用方法和输入，输出放在独立目录。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py l3 --output runs/inference
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py l4 --output runs/training
```

每次运行会将指定输入复制到临时工作区，按不同实验的清单校验。L3 的标签副本移除 L4 才用到的袋盖字段。L4 另从 PNG 开始，不读取 L3 分数。两个流程均不把 reference 作为模型输入。暂存和校验时会读取标签文件。开发标签在编码完成后才用于拟合或校准。主切分先保存预测，再用评估答案计分。标签随包提供，不构成保密评测。

完整通过当前命令的检查后，输出根目录生成 `run.json`。失败的实验会尽量保留 `.failed` 子目录。某个阶段写出的 `complete.json` 不能单独证明整条命令通过。与参考分数的逐行对照由独立的 `verify.py --pred` 完成。

| 输出路径，相对本次 --output | 核对内容 |
|---|---|
| `l3/result.json`、`l3/items.jsonl` | 原图与局部的正误转换、128 个配对的题目 |
| `l3/raw.jsonl`、`l3/calibration.json` | 288 个视图的四项原始分数、四条分类分界 |
| `l4/main.weights.json`、`l4/*.weights.json` | 主切分、每折及诊断用分类层，保存在本机 |
| `l4/pred.jsonl`、`l4/summary.json` | 2,560 行预测、各家族与类别、两两比较、四格全对 |
| `l4/masked.jsonl`、`l4/exchange.jsonl` | 256 个遮挡判断与 2,048 个训练标签交换判断 |
| `l4/diagnostic.json`、`l4/independent.json` | 反证与独立核算结果 |
| `l4/complete.json` | 验收条件、阶段耗时与产物摘要 |

## 5　验收与差异定位

1. L3 的 15 个数值应为驳领 33、50、24、7、+17，腰袋 43、26、6、23、−17，合计 76、76、30、30、0。次序依次为整图正确、局部正确、改对、改错、净差。
2. L4 的 E4 原切分应为 52/64、60/64，按家族留一应为 84/96、88/96。独立程序由预测和真值重建计数。全流程还核对 E1、E2 与 L3 的 256 个共同决策。
3. `verify.py --pred` 以分组、图像、属性与方法配对。全部 2,560 个判断必须相同，任一分数的绝对差不得超过 0.0001。若要核对反证，比较 `l4/diagnostic.json` 和 [reference/diagnostic.json](reference/diagnostic.json)。同分、异常及未收敛需单独查明。
4. 出现差异时，保留本次输出，依次核对 Python 与安装包、三份模型文件、输入哈希、取景像素、特征、系数与分界。不要为追平参考数字修改门槛。不存在相同文件名覆盖式续跑。不同硬件和操作系统的数值一致性尚待验证。

## 6　代码导读

- [reproduce.py](reproduce.py) 负责按实验暂存原始输入，管理子进程及核对两个实验的交集。
- [L3 编码](src/infer.py) 与 [L3 判分](src/l3.py) 用原模型的类别分差重建表 1。[表格检查](src/check_table.py) 按逐件记录复算。
- [L4 编码](src/encode.py) 提取分类器前的 768 维特征、32 维灰度线条特征及诊断视图。[训练](src/train.py) 在每次分组内拟合、保存和重载权重。[统计](src/summarize.py) 与[独立复算](src/independent.py) 从不同路径核对。内部脚本由入口按预期目录运行。
- [数据说明](docs/DATA.md) 列明分组、属性、配对单位与局限。训练日志、临时工作区及模型不属于审阅包。
