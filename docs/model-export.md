# 模型导出方法（HF checkpoint → Flare runtime core）

本 fork 自导出模型的实操手册。以 **DeepSeek-V4.1-Flash-1214 在 8×RTX PRO 6000 96GB（SM120，机型代号 gb202）上的 TP4 与 TP8** 实战为准：TP4 于 2026-12-17 至 12-19 跑通，产出的 core 现役于生产；TP8（84G 卡路线）于 2026-12-21 至 22 跑通（见 [§4](#4-配置与性能) 的 TP8 表）。通用概念（core 格式、缓存、签名）看上游文档 `docs/model-preparation.md`、`docs/core-format-design.md`、`docs/signing.md`；本文只写「怎么做、坑在哪」。

## 0. 结论先行

```sh
ignition export <checkpoint目录> --gpus <卡号> \
  --prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention --packed-prefill
# autotune 用默认（不加 --autotune-effort），约 30 分钟出一个 core
```

- 这是上游维护者给的自导出「合格配置」：32K 冷预填约 77k tok/s，是默认导出（chunk 4096、不开 row-shard）的 **2.13 倍**。
- 现役生产 core `gb202-tp4-202612182217` 就是这条命令导的（2026-12-19 05:49:42 至 06:19:07，rc=0）。
- 起导前两件事必须对：**flashinfer 不能落在 12-10 至 12-11 的坏窗**（否则 autotune 4 分钟即死），**recipes 检出用 PR 428 那一笔**（recipes main 与引擎 main 的 API 脱节）。见 [§3](#3-坑都踩过)。
- **TP8（8 卡，`--gpus 0-7`）同样可用**：先给 recipes 检出打 `scripts/self-export/patches/recipes_tp8_rowshard.patch`（含 row-shard；只要 TP8 不要 row-shard 用 `recipes_tp8.patch`，二者选一），导出命令其余不变。冷预填 16K 约 76k / 32K 约 92k / 64K 约 98k tok/s（比 TP4 A2 高 15 至 20%），每卡模型常驻 53.9 GiB，可在 84G 卡上跑（`--memory-limit 83G` 实测）。

## 1. 导出前要知道的事实

| 事实 | 含义 |
|---|---|
| 只有 HF → Flare 单向 | `ignition export` 把 Transformers checkpoint 做成 Flare core；**没有 Flare → HF**，core 也不能交给 vLLM 用（没有 `config.json`，权重是不透明分块）。vLLM 一律用 HF 源权重 |
| core 与硬件绑定 | 绑定 GPU 架构（`sm_120`）、TP 大小、机型代号（`gb202-tp4`）；换卡型或换 TP 都要重导。**每个 TP 尺寸一个 core** |
| TP 可选档位 | 配方原状 1 / 2 / 3 / 4 / 6（没有 8）；**TP8 可用**：给 recipes 检出打一处临时补丁（`scripts/self-export/patches/recipes_tp8_rowshard.patch`）后 `--gpus 0-7` 可导，12-22 实测冷预填比 TP4 A2 高 15 至 20%（[§4](#4-配置与性能)）。TP6 未采用（当前 flashinfer 的 DcpAllToAll world 白名单没有 6） |
| 导出占卡 | 全程占满所选 GPU（导出机习惯用 GPU 4-7，0-3 留给测试引擎） |
| 磁盘 | 源 checkpoint 510 GB（92 文件）+ 产物约 483 至 509 GB（TP4）；TP8 core 目录约 575 至 594 GB（`du` 读数含与其他 core 硬链接共享的载荷，独有部分约 52 GB），落在 `paths.core_cache`（默认 `/root/.cache/flare/cores/models/<Model>/gb202-tp4-<ts>/` 或 `gb202-tp8-<ts>/`） |
| 多 core 共享权重载荷 | 同一 checkpoint 的多个 core **硬链接共享**权重载荷（约 474 GB）。`du -sh` 一次读数是去重视觉差，删一个 core 只释放它独有的图数据（几 GB 级）——别按 `du` 读数估可回收空间 |
| 耗时 | 27 至 54 分钟，取决于配置（见 [§4](#4-配置与性能)）。完成与否看日志末尾 `END rc=` 和 done 标记 |
| 出网 | 首次装环境要解析 HF / GitHub 源，走代理（导出机用 `socks5h://127.0.0.1:11080` 跳板隧道）；recipes 与依赖装好、checkpoint 在本地之后，导出本身不挂代理也能跑 |

## 2. 步骤

### 2.1 环境

导出机的环境根目录 `/root/qwen4_export_1211`（沿用 Qwen4 导出役，下文记 `$Q`），实测组合：

| 组件 | 版本 / 提交 | 备注 |
|---|---|---|
| Rust | rustc / cargo 1.95.0 | `$Q/rustenv/bin` |
| liburing | 2.6 | 自编译到 `$Q/local/lib`（导出需要 liburing 头文件，上游文档给的是 `liburing-dev`） |
| protoc | 33.0 | `$Q/protoc/bin` |
| Python / uv | 3.12.13 / uv 0.12.5 | venv 在 recipes 检出目录下的 `.venv` |
| recipes（`local-inference-lab/hyperflare-recipes`） | 检出 `0146d370`（PR 428，把 1214 注册为 deepseek41 配方的第二个 checkpoint） | **不要直接用 recipes main**，见 [坑 1](#3-坑都踩过) |
| ignition（引擎仓 `heliopause`，`uv.lock` 里记作 `NVIDIA/hyperflare-inference.git`） | `58ff38e2`（main） | row-shard 系列旗标从这里才有 |
| flashinfer-python（`uv.lock` 里记作 `local-inference-lab/flashinfer.git`） | **`69ede083`** | 12-19 实测可用；坏窗见 [坑 2](#3-坑都踩过) |

建环境（照导出机的实跑顺序）：

```sh
Q=/root/qwen4_export_1211
export PATH=/root/.local/bin:/usr/local/bin:$PATH:$Q/rustenv/bin
export PROTOC=$Q/protoc/bin/protoc CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PKG_CONFIG_PATH=$Q/local/lib/pkgconfig
export LD_LIBRARY_PATH=$Q/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd $Q/src                                   # hyperflare-recipes 检出
git checkout 0146d370
uv sync --extra test --no-progress          # 第一次：GitHub 源要走代理
uv lock --upgrade-package ignition && uv sync --extra test --no-progress   # ignition 升到含 row-shard 旗标的 main
grep -n -E 'hyperflare-inference.git|flashinfer.git' uv.lock               # 核对两处提交号
```

### 2.2 导出命令

```sh
.venv/bin/ignition export /deepseek/DeepSeek-V4.1-Flash-1214 --gpus 4-7 \
  --prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention --packed-prefill --verbose
```

位置参数可以是配方别名（`deepseek-v4.1-flash-1214`）、HF 仓库 id 或本地 checkpoint 目录；这里传的是本地目录。`--gpus` 的卡数就是 TP 大小。

合格配置的四个旗标（释义取自模型作用域 help，见 [坑 3](#3-坑都踩过)）：

- `--prefill-chunk-size 16384`：每个预填步最多处理的 prompt token 数（64 的倍数，上限 1,048,576；默认 4096）。
- `--row-shard-prefill`：把可切分的 prefill 分支输出收敛成每 rank 一段连续行分片，在分片上做行内 residual mixing，再把归一化后的分支输入 gather 回整行（默认整行）。
- `--row-shard-attention`：让可切的 prefill 注意力层也在各 rank 的行分片上跑（复制注意力投影 + KV gather）；依赖 `--row-shard-prefill`。
- `--packed-prefill`：为并发的短 prompt、命中前缀的 prompt 突发准备「多请求打包」的纯文本 terminal prefill 图（默认关）；设计见 `docs/packed-prefill-design.md`。
- `--autotune-effort` 不加即 `default`：对剪枝后的候选内核集跑竞速；`off` 只用启发式（12-17 的第一个 core 用的就是 off）。

产物落在 `/root/.cache/flare/cores/models/DeepSeek-V4.1-Flash-1214/gb202-tp4-<ts>/`，日志末尾是 `Exported cache entry: <目录>`。合格配置的阶段耗时（12-19 实测，总计 29 分 25 秒）：Load weights 102.5s → embedding tables 188.8 GiB → graph catalog 15.9s → tune kernels 555.8s → compile forwards 283.0s → warm compiled forwards 317.3s → prepare serving graphs 153.8s → materialize weight payloads 129.7s → 发布与提交。

**TP8 导出**：在 recipes 检出（`0146d370`）上先打补丁（见 [§3](#3-坑都踩过) 坑 6），然后把 `--gpus` 改成 `0-7`，其它旗标与上面完全相同：

```sh
git -C $Q/src apply <仓库>/scripts/self-export/patches/recipes_tp8_rowshard.patch
.venv/bin/ignition export /deepseek/DeepSeek-V4.1-Flash-1214 --gpus 0-7 \
  --prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention --packed-prefill --verbose
# 产物：gb202-tp8-<ts>/（12-22 实测 09:08:52 → 09:41:27，约 33 分钟，rc=0）
```

`recipes_tp8_rowshard.patch` 是相对 `0146d370` 的完整补丁（含 TP8 白名单、CSF scale scratch 128 对齐、row-shard 白名单 `(2, 4, 8)`）；`recipes_tp8.patch` 只有前两项（无 row-shard，导出约 78 分钟）。两个补丁**二选一**，不要叠打。

**后台跑法**：远程（如经 paramiko）起 `nohup … &` 会让通道挂到 EOF（启动其实成功），所以一律「脚本 + 日志 + done/fail 标记」，事后看标记或 `pgrep`。仓库带了参数化的启动脚本 `scripts/self-export/run_export.sh`，默认即合格配置：

```sh
Q=/root/qwen4_export_1211 D=/root/self_export_ops \
  scripts/self-export/run_export.sh /deepseek/DeepSeek-V4.1-Flash-1214 4-7
# 完成标记：$D/DONE-<名字>；失败：$D/FAIL-<名字>；日志：$D/export_<名字>.log
# 导默认 core：FLAGS=" " bash scripts/self-export/run_export.sh <checkpoint> 4-7
# 只看命令不起导：DRYRUN=1 bash scripts/self-export/run_export.sh <checkpoint> 4-7
```

### 2.3 验签与核对

```sh
flare-out-077 inspect --trust-store <trust.toml> \
  /root/.cache/flare/cores/models/DeepSeek-V4.1-Flash-1214/gb202-tp4-202612182217
```

- 语法只认 `--trust-store <PATH>`（默认读 `/root/.config/flare/trust.toml`），不要带 approve-key。
- 开发发布的 core 默认用 `/root/.config/flare/development-publisher.json` 里的公钥验；换到没有这个文件的机器，用 `--trust-store` 指向含 `local-development` 条目的 trust.toml，或 `--publisher-keys` 给出 publisher 文件。

合格配置 core 的期望输出（节选）：

```
publisher          local-development (signatures verified)
signing key        2110f342…cdd2 · development key
deployment         gb202-tp4
hardware           gb202 · architecture sm_120
context            1,048,576 tokens
prefill chunk      16,384 tokens
concurrency        32 requests · 4 ranks
speculation        widths 1, 2, 3, 4, 5, 6, 7, 8
reproduction       ignition export DeepSeek-V4.1-Flash-1214 --gpus 0-3 --max-concurrency 32
                   --prefill-chunk-size 16384 … --row-shard-prefill --row-shard-attention
                   --packed-prefill --autotune-effort default
```

`reproduction` 行就是导出时的完整命令，可以拿它原样重导。

### 2.4 起服务（开发签名的 core）

core 由导出机的开发密钥签名（namespace `local-development`；没有 `[publishing]` 配置时导出会自动生成每用户一把）。起引擎要三样：发布者指纹、信任存储、显式放行。

```sh
# 指纹 = development-publisher.json 里 public_key 原始字节的 sha256
python3 -c "import hashlib,json;p=json.load(open('/root/.config/flare/development-publisher.json'));p=p[0] if isinstance(p,list) else p;print(hashlib.sha256(bytes(p['public_key'])).hexdigest())"

flare run <core目录>/model.safetensors --gpus 0,1,2,3 --max-concurrency 32 \
  --scheduler-policy balanced --kv-cache-limit memory --embedding-table-storage ram \
  --served-model-name DeepSeek-V4.1-Flash-1214 --host 0.0.0.0 --port 8123 \
  --api-key-file <key文件> --bypass-performance-check \
  --dangerously-approve-key <指纹> --dangerously-accept-publisher local-development \
  --trust-store <trust.toml>
```

- **trust store** 是 TOML 的 `[[trusted]]` 表数组，每项 `fingerprint` / `namespace` / `public_key` / `name` / `identity`；生产机的 trust.toml 含上游 Lab 与本机开发签名者两条。撤销用 `flare trust revoke`。
- **`--embedding-table-storage ram`**：engram 嵌入表（188.8 GiB）全部常驻内存、**不落盘**——SSD 寿命考虑，是我们的硬要求；需要主机内存 1.5 TB 这一档。
- `--api-key-file` 一行一个 key、权限 600。key 的值不写进仓库。
- 84G 卡（如 RTX PRO 6000D）：TP4 core 每卡常驻约 76 GiB 装不下，用 TP8 core（每卡模型常驻 53.9 GiB、KV 池约 35.0M tokens）并加 `--memory-limit 83G`（12-22 在 96G 卡上实测模拟：每卡实占 84,996 MiB、启动 154 秒、冒烟 `12*13=156` 通过；真 84G 卡余量约 0.6 GiB，建议下调到 80G 留余量，未实测）。
- 起好后探针：`/health` 200；`/v1/models` 有模型名与 `max_model_len`；`/version`（本 fork 加的，`FLARE_BUILD_VERSION` 构建标识）；非流式与流式对话各一次。加载约 1.5 至 2.5 分钟。

### 2.5 搬到服务机

- 全量：`rsync -aH --partial`（`-H` 保硬链接，`--partial` 可续传）。509 GB 走 1GbE 约 75 分钟；两侧用 `du -sb` 字节数与文件数（197）核对，抽样 sha256。
- 增量（服务机已有同一 checkpoint 的旧 core）：`rsync -aH --link-dest=<服务机旧 core 目录>`，权重载荷的相同文件在服务机本地硬链接（零网络），只传新 core 独有的图数据（几十 GB）。
- 随 core 一起带过去的：引擎二进制、`development-publisher.json`（只有公钥）、trust.toml、启停脚本。

## 3. 坑（都踩过）

1. **recipes main 与引擎 main 脱节**。recipes main 的 `deepseek41/bootstrap.py` import 了 `ignition.preparation.compile_pool.worker_device_bytes_override`，这个 API 是 recipes 侧 PR 442 引入的，引擎 main 的 ignition 包里没有 → `ignition export` 第一步就 ImportError，`uv lock --upgrade-package ignition` 也救不了。**解法：recipes 检出退回 PR 428 的提交 `0146d370`**，配引擎 main 的 ignition。上游补齐之前一直这么做。
2. **flashinfer 坏窗（12-10 至 12-11 的提交）**。`uv.lock` 钉在 `9073e670` 一类坏窗提交时，autotune 4 分钟即死于 rank preparation，报 `preparation used undeclared programs for prefill4096.layer0.experts`（[上游 issue 1235](https://github.com/NVIDIA/hyperflare-inference/issues/1235)）。修法 `uv lock --upgrade-package flashinfer-python && uv sync`；12-19 实测 `69ede083` 可用。要逐字节复现同一环境，直接把 `uv.lock` 里 flashinfer 的提交号改成 `69ede0835dd76d2f76d35015b938451f5247760e` 再 `uv sync`（uv 不校验提交号是不是分支头，`uv lock --check` 实测通过）。
3. **row-shard 旗标只在模型作用域 help 里**。`ignition export --help` 不列 `--row-shard-prefill` / `--row-shard-attention`，要 `ignition export deepseek-v4.1-flash-1214 --help` 才看得到。按通用 help 判「旗标缺失」会误判、白白不敢起导。
4. **`reasoning.effort: "disabled"` 是本 fork 的同义词补丁**，上游只认 `none`。对上游构建的引擎复现问题要用 `none`，否则 400 假阳性。
5. **autotune off 是绕路不是终点**。早先在 SM120 上多候选内核调优卡 `representative benchmark` 报错，所以 12-17 的第一个 core 用了 `--autotune-effort off`；真正的根因是坑 2 的 flashinfer 坏窗。修好后 autotune default 全程通过，而且预填更快（见 [§4](#4-配置与性能)）。
6. **TP8 默认被配方白名单挡住**。`_DS41_WORLD_SIZES = (1, 2, 3, 4, 6)`、row-shard 只放 `(2, 4)`。打 `scripts/self-export/patches/recipes_tp8_rowshard.patch`（选一）后可导 TP8 + row-shard：① 两处 world size 白名单加 8；② `weights.py` 的 MXFP4 CSF `scale_scratch` 按 128 向上对齐——`2304/8 = 288` 不是 128 的倍数，b12x 的 W4A8-MX 把专家中间维 ceil-tile 到 384（+33% 专家计算、权重读），按 288 分配的 scratch 会被 `prepare_csf_block_weights` 拒绝（`Caller-owned CSF scale scratch must cover the prepared native layout`）；③ `row_shard_prefill_world_sizes` 加 8（其余链路 DmaAllReduce、DcpAllToAll 本来就支持 8）。**TP6 未采用**：当前 flashinfer `69ede083` 的 `DcpAllToAll` world 白名单没有 6，需改 b12x 源码；6 卡冷预填也更慢（1.4 至 1.9 万 tok/s），按用户令不再研究。
7. **文件句柄**：导出要开大量文件句柄，脚本统一先 `ulimit -n 65536`（上游文档的硬要求）。
8. **远程后台化**：见 [§2.2](#22-导出命令)，用标记文件 + `pgrep` 事后确认。

## 4. 配置与性能

同一台机、同一模型、同一套探针（单流冷前缀，`max_tokens=4` 取首 token；12-19 实测）：

| 导出配置 | core | 预填 4K | 预填 16K | 预填 32K | 导出耗时 |
|---|---|---|---|---|---|
| chunk 4096，autotune off（12-17 默认） | `gb202-tp4-202612170956` | 19.6 至 24.9k | 32.0 至 33.6k | 35.8 至 36.0k | 29 分钟 |
| chunk 4096，autotune default（A1） | `gb202-tp4-202612182142` | 21.2 至 30.2k | 42.1 至 42.6k | 45.4 至 47.3k | 54 分钟 |
| **chunk 16384 + row-shard 两件套 + packed-prefill，autotune default（A2，现役）** | **`gb202-tp4-202612182217`** | **30.6 至 36.6k** | **65.0 至 66.1k** | **76.8 至 77.1k** | 29 分钟 |

（预填单位 tok/s。）

- 生产机复测（A2）：16K 冷预填 64.0 至 65.0k tok/s，旧 off core 是 32 至 34k，当场翻倍。
- decode 三个 core 差别不大，且随内容可预测性（MTP 接受率）走：散文续写约 284 tok/s，原样抄写能到 610 tok/s——选配置看预填。

### TP8（8 卡；84G 卡路线，2026-12-21 至 22 实测）

同一台机（8×96G）、同一 checkpoint、同一套冷预填探针（唯一前缀防缓存，每档 2 轮）：

| 导出配置 | core | 预填 4K | 预填 16K | 预填 32K | 预填 64K | 导出耗时 |
|---|---|---|---|---|---|---|
| chunk 4096，autotune default，无 row-shard（`recipes_tp8.patch`） | `gb202-tp8-202612211529` | 24.8 至 26.7k | 36.0 至 36.2k | 37.3 至 38.5k | 39.0 至 39.1k | 约 78 分钟 |
| **chunk 16384 + row-shard 两件套 + packed-prefill，autotune default（`recipes_tp8_rowshard.patch`）** | **`gb202-tp8-202612220140`** | **40.4 至 41.6k** | **76.3 至 76.5k** | **91.8 至 92.9k** | **95.7 至 98.9k** | 约 33 分钟 |

（预填单位 tok/s；括号内实际 prompt tokens：4K ≈ 3,597、16K ≈ 14,244、32K ≈ 28,440、64K ≈ 56,832。）

- **TP8 + row-shard 比 TP4 A2 高 15 至 20%**（16K 76k 对 66k、32K 92k 对 77k、64K 98k），每卡模型常驻 53.88 GiB（TP4 约 76 GiB）、83G 上限下 KV 池 35.0M tokens、启动 154 秒、冒烟 `12*13=156` / stop。
- 同为无 row-shard 的默认档，TP8 比 TP4 A1（16K 42k / 32K 46k）慢约 15%：专家分片 288 被 b12x 补到 384（+33% 专家计算）、8 卡环步数更多且跨 NUMA socket；移植 row-shard 后反超。
- 12-22 时 .111 该模型下有三个 core：`gb202-tp4-202612182217`（483G）、`gb202-tp8-202612211529`（575G）、`gb202-tp8-202612220140`（`du` 594G，与前者硬链接共享、独有约 52G）。
- 过程记录：[.241 issue 8](http://10.10.3.241:3000/xzw/hyperflare-inference/issues/8)（.111 `/root/flare_tp68_ops_1221/`：导出日志、启停脚本 `serve_tp68.sh`、探针 `prefill_probe_tp68.py`、补丁 `.bak`）。

## 5. 相关

- 上游：`docs/model-preparation.md`（环境与 core 概念）、`docs/cli-design.md`（ignition 旗标、签名与本地开发）、`docs/signing.md`（开发 core 升正式签名：`ignition-core sign`）、`docs/packed-prefill-design.md`。
- 本 fork 的补丁清单见分支 `patches-main` 的 README；构建、测试门、上生产 SOP 与回退链见 Gitea 上的交接 issue。
