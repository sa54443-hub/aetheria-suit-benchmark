# 第三方模型、软件与数据来源

本文覆盖 L3 原图推理复现和 L4 分类层训练。两项实验使用同一批 96 张自制西装设计图。**第三方模型和 Python 软件包均由运行者另行取得。** 本研究包没有附带第三方权重、模型配置文件、安装包、虚拟环境、Fashionpedia 照片、原始标注文件或数据集工具。首次联网安装和获取模型时，将访问相应的外部服务。已有完整且版本相符的文件时，可在本地核对。

包内参考结果包括这批自制图的逐项预测、分数和诊断统计，供核对研究结论。它们与运行时另行获取的模型参数分开保存。本文记录所用版本及上游声明。各项材料遵循各自的条款。本文不授予本项目的代码、图像、输出或第三方材料的发布及使用许可。

## 模型与代码

| 对象 | 来源与用途 | 许可声明及范围 |
| --- | --- | --- |
| resoa 服装属性模型 | [resoa/garment-attributes 模型卡](https://huggingface.co/resoa/garment-attributes#license--attribution) · [指定提交的说明文件](https://huggingface.co/resoa/garment-attributes/blob/46d1d8f60b2eed2e86b67a27591646ded05386f7/README.md) | 发布者将权重标为 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)。已核对指定提交的 README 原文及仓库元数据，二者一致。该声明明确指向权重，未据此推定其他文件的授权。 |
| Google SigLIP 2 | 上游模型卡注明其基础模型为 [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224)。参见 [Tschannen 等，2025](https://arxiv.org/abs/2502.14786)。 | Google 模型页标注 Apache-2.0。实验直接使用 resoa 的检查点，无须另行获取 Google 的权重。未追溯上游训练所用基础模型的具体提交。 |
| 模型运行代码 | 由外部安装的 [Transformers 4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/siglip/modeling_siglip.py) 提供 SigLIP 实现。 | 该版本代码采用 [Apache-2.0](https://github.com/huggingface/transformers/blob/v4.57.6/LICENSE)。本研究包不附带 resoa 训练脚本或 Google [big_vision](https://github.com/google-research/big_vision) 源码。 |

两项实验固定使用 `46d1d8f60b2eed2e86b67a27591646ded05386f7`。获取程序按下表校验文件，使用本地文件时也需通过校验。L4 在自制图上训练独立分类层，保持预训练视觉模型参数不变。哈希值只能核对文件内容，不能代替许可。

| 外部文件 | SHA-256 |
| --- | --- |
| `model.safetensors` | `b82c502aa466fa1251456b9741502005ebc5e9e021c33250421fc57a563d5b7a` |
| `config.json` | `984dd5708b3c676a798a1fc4fd62c9534a119ef5d715225758b41a929757eaae` |
| `preprocessor_config.json` | `e368a68530a8415f0a3529c57e265cafe31b7849f8ab14df864edd5bbf01f063` |

## Fashionpedia 的三类材料

resoa 发布者说明，训练时使用了 Fashionpedia 的服装实例和属性标注。参见 [Jia 等，Fashionpedia，ECCV 2020](https://arxiv.org/abs/2004.12276)。本实验将原模型的四个输出对应到平驳领、戗驳领、嵌线袋和贴袋，在自制设计图上进行两项二选一比较。此处的中文名称与配对方式用于本实验。复现无需下载 Fashionpedia。

[Fashionpedia 官方使用条款](https://fashionpedia.github.io/home/data_license.html)分开规定了以下材料。

- **标注、分类本体及网站**采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。如另行使用适用该许可的材料，应保留署名、许可链接，并说明所作修改。
- **软件**另有源代码和二进制再分发条件，涉及版权声明、许可条件及免责声明。详见上述条款的 Software 段。
- **照片**的版权归各自权利人。官方列出 Flickr、Unsplash、Burst、Freestocks、Kaboompics 和 Pexels 各来源的使用条款。未逐图核实这些照片的权利，不能以标注许可或模型许可推定可使用、展示或再分发照片。

## Python 依赖

复现环境为 Windows x64、CPython 3.12.10。解释器另行安装，参见 [Python 3.12 许可说明](https://docs.python.org/3.12/license.html)。下表按已核对的 wheel 列出发行包名称、版本和主要许可。名称链接至对应的 PyPI 版本页。合并包使用同一份 30 项安装清单。表中“环境”列按最初的独立复现环境区分，L3、L4 共用前 26 项，L4 另加最后 4 项。具体 wheel 以配套安装清单内的 SHA-256 为准，未核实其他平台的构建产物。

| 软件包及来源 | 版本 | 主要许可 | 环境 |
| --- | --- | --- | --- |
| [certifi](https://pypi.org/project/certifi/2026.11.20/) | 2026.11.20 | MPL-2.0 | L3、L4 |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.3/) | 3.5.3 | MIT | L3、L4 |
| [colorama](https://pypi.org/project/colorama/0.4.6/) | 0.4.6 | BSD-3-Clause | L3、L4 |
| [filelock](https://pypi.org/project/filelock/4.6.2/) | 4.6.2 | MIT | L3、L4 |
| [fsspec](https://pypi.org/project/fsspec/2026.9.0/) | 2026.9.0 | BSD-3-Clause | L3、L4 |
| [huggingface_hub](https://pypi.org/project/huggingface-hub/0.36.2/) | 0.36.2 | Apache-2.0 | L3、L4 |
| [idna](https://pypi.org/project/idna/3.22/) | 3.22 | BSD-3-Clause | L3、L4 |
| [Jinja2](https://pypi.org/project/Jinja2/3.1.6/) | 3.1.6 | BSD-3-Clause | L3、L4 |
| [MarkupSafe](https://pypi.org/project/MarkupSafe/3.0.4/) | 3.0.4 | BSD-3-Clause | L3、L4 |
| [mpmath](https://pypi.org/project/mpmath/1.3.0/) | 1.3.0 | BSD-3-Clause | L3、L4 |
| [networkx](https://pypi.org/project/networkx/3.7/) | 3.7 | BSD-3-Clause | L3、L4 |
| [numpy](https://pypi.org/project/numpy/2.0.0/) | 2.0.0 | BSD-3-Clause（另有组件条款） | L3、L4 |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Apache-2.0 OR BSD-2-Clause | L3、L4 |
| [pillow](https://pypi.org/project/pillow/10.4.0/) | 10.4.0 | HPND（另有组件条款） | L3、L4 |
| [PyYAML](https://pypi.org/project/PyYAML/6.0.5/) | 6.0.5 | MIT | L3、L4 |
| [regex](https://pypi.org/project/regex/2026.12.10/) | 2026.12.10 | Apache-2.0 AND CNRI-Python | L3、L4 |
| [requests](https://pypi.org/project/requests/2.34.2/) | 2.34.2 | Apache-2.0 | L3、L4 |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache-2.0 | L3、L4 |
| [setuptools](https://pypi.org/project/setuptools/81.0.0/) | 81.0.0 | MIT | L3、L4 |
| [sympy](https://pypi.org/project/sympy/1.14.0/) | 1.14.0 | BSD-3-Clause（另有组件条款） | L3、L4 |
| [tokenizers](https://pypi.org/project/tokenizers/0.22.2/) | 0.22.2 | Apache-2.0（见下方说明） | L3、L4 |
| [torch](https://pypi.org/project/torch/2.11.0/) | 2.11.0 | BSD-3-Clause（另有组件条款） | L3、L4 |
| [tqdm](https://pypi.org/project/tqdm/4.70.2/) | 4.70.2 | MPL-2.0 AND MIT | L3、L4 |
| [transformers](https://pypi.org/project/transformers/4.57.6/) | 4.57.6 | Apache-2.0 | L3、L4 |
| [typing_extensions](https://pypi.org/project/typing-extensions/4.16.0/) | 4.16.0 | PSF-2.0 | L3、L4 |
| [urllib3](https://pypi.org/project/urllib3/2.8.1/) | 2.8.1 | MIT | L3、L4 |
| [joblib](https://pypi.org/project/joblib/1.5.3/) | 1.5.3 | BSD-3-Clause | L4 |
| [scikit-learn](https://pypi.org/project/scikit-learn/1.8.0/) | 1.8.0 | BSD-3-Clause | L4 |
| [scipy](https://pypi.org/project/scipy/1.17.1/) | 1.17.1 | BSD-3-Clause（另有组件条款） | L4 |
| [threadpoolctl](https://pypi.org/project/threadpoolctl/3.6.0/) | 3.6.0 | BSD-3-Clause | L4 |

本表按安装包的元数据、随附许可及声明文件整理。`OR` 表示可按相应条款选择许可，`AND` 表示需同时留意所列条款及其适用部分。特别注意以下情况。

- 本次核对的 `tokenizers` 0.22.2 wheel 元数据标为 Apache 软件许可，未找到独立许可文件。表中的版本依据为[上游 v0.22.2 的许可证](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE)。
- `torch` 的发行包版本为 2.11.0，本次运行时显示 2.11.0+cpu。NumPy、SciPy、Pillow、PyTorch 等发行包另含组件说明。例如数值库涉及 OpenBLAS，图像库涉及 JPEG 和 PNG 实现。PyTorch 和 Requests 还随附 NOTICE。表内主许可不能覆盖这些组件的全部条款。
- 本说明仅覆盖从外部获取并安装依赖的复现方式。若将来一并提供模型、运行环境、镜像、派生参数或其他材料，须按实际分发内容重新核对许可、署名、变更说明、NOTICE 及其他义务。关于 Apache-2.0 许可下的再分发，见[许可原文第 4 条](https://www.apache.org/licenses/LICENSE-2.0)。
