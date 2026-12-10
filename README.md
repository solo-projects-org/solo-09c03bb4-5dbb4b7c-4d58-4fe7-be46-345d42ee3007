# DPO 多机微批协调 API（DPO Coordinator）

面向**多机 / 多 worker 微批汇总变长偏好对**的 DPO 协调服务：维护无偏置的
`V×D` 当前权重与参考权重，按“开步（对号集 + β + 学习率）→ 收微批 →
评估 / 提交 / 中止”的状态机工作，保证补齐掩码不泄漏、梯度按全步对均摊、
重传单计、步内参考冻结、非法/冲突输入拒收且原状不变。

纯 Python 标准库 HTTP 服务 + NumPy 分块数学；提供 Dockerfile 与
Docker Compose（`mem_limit: 128m`，同时监听 `8080` 与 `8000`）。

## 1. 数学约定（与题面锚点逐位核对）

权重 `W ∈ ℝ^{V×D}`（行=词号，列=隐维），无偏置。位置 `j` 的隐向量
`h_j ∈ ℝ^D`、词号 `t_j ∈ [0,V)`、掩码 `m_j ∈ {0,1}`。

* 位置 logits：`z_j = W · h_j`（即 `z_{j,v} = Σ_d W_{v,d} h_{j,d}`）。
* 回复分（只统计有效位）：

  ```
  S(W; h, t, m) = Σ_{j: m_j=1} [ z_{j,t_j} − log Σ_{v=0}^{V-1} exp(z_{j,v}) ]
                = Σ_{j: m_j=1} log_softmax(z_j)[t_j]
  ```

  `m_j=0` 的位**不参与前向、反向与指纹之外的任何计算**，因此增删零掩码位
  结果不变（无 padding 泄漏）。

* 偏好对相对参考分差：

  ```
  Δ = (S_chosen(W) − S_chosen(W_ref)) − (S_rejected(W) − S_rejected(W_ref))
  ```

* 损失（β 为**外层乘子**，即题面“β 乘胜负相对参考分差的负对数 sigmoid”）：

  ```
  L = β · (−log σ(Δ)) = β · softplus(−Δ)
  ```

* 单对梯度 `g_p = ∂L_p/∂W`（参考权重固定）。开步声明 `N` 个对号；微批到达时
  逐对累计 `Σ_p g_p`，提交时按**全步声明对**均摊并做普通梯度下降：

  ```
  W_new = W − lr · (1/N) · Σ_{p=1..N} g_p
  ```

锚点：`W0 = W_ref = [[1000,0],[0,0]]`；胜方有效位 `h=[1,2], t=0`，附零掩码位
`h=[9,9], t=1, m=0`；败方 `h=[0,2], t=1`；`β=lr=1`，连跑两步：

| 步 | 损失 | `W[0,1]` |
|---|---|---|
| 1 | 0.6931471806 (= ln2) | 0.5000000000 |
| 2 | **0.2138249429 → 0.213825** | **0.8391249675 → 0.839125** |

服务默认以 float32 分块计算、float64 累加权重/梯度，锚点第二步实测
`loss=0.213824928`、`W[0,1]=0.839124927`，与题给值偏差 < 5e-8（要求 ≤1e-5）。
若需要完全 float64 路径，可在导入后设置
`dpo_coordinator.math_core.COMPUTE_DTYPE = np.float64`（自检的有限差分即如此）。

## 2. 启动

### Docker Compose（推荐）

```bash
cd /workspace
docker compose up --build -d
docker compose ps                 # healthcheck 转 healthy
curl -s http://127.0.0.1:8080/health
```

* 端口：`8080`（主）与 `8000`（兼容常见约定）均映射到宿主；
* 容器内存上限 `128 MiB`（`docker-compose.yml` 中 `mem_limit`）；
* 构建时优先使用 `vendor/numpy-2.4.6-cp311-...whl` 离线安装，不匹配平台时回退 PyPI；
* 健康检查：`GET /health`。

### 本地直接运行（开发/验证）

```bash
python3 -m pip install -r requirements.txt   # 仅需 numpy
python3 -m dpo_coordinator                     # 监听 0.0.0.0:8080,8000
# 或：DPO_PORTS=18080 python3 -m dpo_coordinator
bash scripts/run_local.sh
```

环境变量：`DPO_HOST`（默认 `0.0.0.0`）、`DPO_PORTS`（逗号分隔，默认
`8080,8000`；`DPO_PORT` 单端口也兼容）、`DPO_LOG_LEVEL`、`DPO_BLAS_THREADS`
（默认按 cgroup CPU 配额自动设置 BLAS 线程数，上限 8）。

## 3. HTTP API

基址 `http://127.0.0.1:8080`，所有请求/响应均为 JSON（二进制微批除外）。
`GET /` 返回机器可读端点清单（`Accept: text/html` 时返回状态页）。

### 3.1 健康与状态

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{"ok":true,"status":"ok","phase":"idle\|open","V":..,"D":..}` |
| GET | `/api/v1/state` | 全局状态：阶段、权重形状、当前步摘要、累计计数 |
| GET | `/api/v1/steps` | 当前步 + 最近历史摘要 |
| GET | `/api/v1/steps/{sid}` | 单步状态（声明对、已收对、缺失对） |
| POST | `/api/v1/reset` | 清空步/历史/计数（保留权重），便于测试隔离 |
| GET | `/debug/rss` | 服务进程 `VmRSS` 与 `ru_maxrss`（KiB） |

### 3.2 权重（仅空闲可改）

```http
PUT /api/v1/weights
Content-Type: application/json

{"weights": [[1000, 0], [0, 0]]}          # 同时设置当前 W 与参考 W_ref
```

也可分别设置：

```json
{"current": [[...]]}                       # 只设当前权重（参考未初始化时自动复制）
{"reference": [[...]]}                    # 只设参考权重
{"current": [[...]], "reference": [[...]]} # 两者形状必须一致
```

* `GET /api/v1/weights/current`、`GET /api/v1/weights/reference` →
  `{"V":2,"D":2,"weights":[[...]]}`。
* `POST /api/v1/weights/sync-reference`：**空闲时**把当前权重复制为参考权重。
  步内调用返回 `409 step_open`，两者保持不变。

### 3.3 开步

```http
POST /api/v1/steps
{"pair_ids": [0, 1, 2], "beta": 1.0, "lr": 1.0}
```

* `pair_ids`：非空、唯一；元素为 int 或 str（浮点整数也接受，布尔拒绝）。
  对号即全步集合，提交时必须全部到齐。
* `beta`、`lr`：有限非负数值（`lr` 亦接受 `learning_rate`）。
* 已有打开的步时再开 → `409 step_already_open`。
* 权重未初始化 → `409 weights_not_initialized`。
* 成功返回 `201` 与 `step_id`（服务端生成 `st_<hex>`；也可用 `step_id`/`id`
  自带），并回显 `missing_pair_ids`。

### 3.4 收微批

```http
POST /api/v1/steps/{sid}/batches
Content-Type: application/json

{
  "batch_id": "optional",
  "pairs": [
    {
      "pair_id": 0,
      "chosen": {
        "h":        [[1.0, 2.0], [9.0, 9.0]],
        "token_ids": [0, 1],
        "mask":     [1, 0]
      },
      "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}
    }
  ]
}
```

回复字段别名（大小写/常见命名均兼容）：

* 隐向量：`h` / `hidden` / `hidden_states` / `vectors` / `embeddings` / `x`；
* 词号：`token_ids` / `tokens` / `word_ids` / `input_ids` / `ids` / `t`；
* 掩码：`mask` / `masks` / `attention_mask` / `padding_mask` / `valid` / `keep`
  （缺省视为全 1）；
* 偏好对角色：`chosen` 别名 `winner/win/positive/chosen_reply/selected`，
  `rejected` 别名 `loser/lose/negative/rejected_reply`；
* 也接受题面简写风格的位置序列：
  `"chosen": {"positions": [[[1,2], 0], [[9,9], 1]], "mask": [1,0]}`，
  或直接把回复写成 `[[h_vector, token_id], ...]`。

校验规则（任一不满足 → 整个微批 `400 invalid_input`，**状态不变**）：
`h` 每行长度等于开步时的 `D`；`token_ids` 长度等于位置数且词号在 `[0,V)`；
`mask` 长度一致且元素为 0/1；隐向量有限；对号属于开步集合；同批/跨批
`pair_id` 不与已收内容冲突。

响应：

```json
{"ok": true, "accepted": 1, "duplicates": 0, "merged_pairs": 1,
 "received_pair_ids": [0], "missing_pair_ids": []}
```

**重传去重**：同一 `pair_id` 且内容指纹（规范化 float64/int64/uint8 的
BLAKE2b）一致 → 计为 `duplicates`，梯度只单计一次；同号不同内容 →
`409 conflict`，整批拒绝、原数据与累计梯度不动。微批为事务：全部对先校验/
计算，再合并。并发请求由全局锁串行化合并，多机同时投递同一对也安全。

> 大负载请用二进制编码（见 §4），避免 JSON 浮点对象在 128 MiB 容器内膨胀。

### 3.5 评估

步内评估（使用**步内冻结的参考权重**与当前权重；开步期间当前权重不变）：

```http
POST /api/v1/steps/{sid}/evaluate
{}                                              # 评估全部已收对
POST /api/v1/steps/{sid}/evaluate
{"pair_ids": [0, 2]}                            # 只评估指定已收对
```

返回每对的 `loss/delta/chosen_score/rejected_score/chosen_ref/rejected_ref`
与聚合 `loss`（已收对的算术平均）。微批原子合并，在途（未完成）微批不会
出现在评估结果中。

无状态评估任意偏好对（不改任何步状态，使用当前 `W` 与 `W_ref`）：

```http
POST /api/v1/evaluate
{"beta": 1.0, "pairs": [ { ...同上... } ]}
```

### 3.6 提交 / 中止

```http
POST /api/v1/steps/{sid}/commit
POST /api/v1/steps/{sid}/abort
```

* `commit`：若声明对有缺失 → `409 missing_pairs`，响应 `detail` 列出缺失
  对号，步保持打开、已收数据与累计梯度保留；全部到齐后
  `W ← W − lr·(grad_sum/N)`，返回
  `{"status":"committed","n":N,"loss":...,"grad_norm":...,"weights_updated":true}`
  并回到 `idle`（结果进入历史）。
* `abort`：丢弃本步全部数据与梯度，回到 `idle`；对已结束/未知步操作 → 404。

### 3.7 状态码与拒收矩阵

| 情形 | 状态 | error code | 状态是否改变 |
|---|---|---|---|
| 步内同步参考 / 改权重 | 409 | `step_open` | 否 |
| 已有开步时再开步 | 409 | `step_already_open` | 否 |
| 未设权重即开步/同步/评估 | 409 | `weights_not_initialized` | 否 |
| 提交时缺对 | 409 | `missing_pairs` | 否（步仍开） |
| 同对重传内容冲突 / 批内同号冲突 | 409 | `conflict` | 否（整批回滚） |
| 重复开空集/重复对号/β、lr 非法 | 400 | `invalid_input` | 否 |
| 形状/长度/词号越界/掩码非法/NaN | 400 | `invalid_input` | 否 |
| 对号不在声明集合 | 400 | `invalid_input` | 否 |
| 未知/已结束 step id | 404 | `not_found` | — |
| JSON 解析失败 / 二进制截断或魔数错 | 400 | `invalid_input` | 否 |

服务对任何请求异常都返回 JSON 错误而不退出；异常堆栈写入容器日志。

### 3.8 偏好造对任务（best-of-N 候选 → 胜负对）

同一提示的多条续写需要先打分、再筛出胜负对。偏好任务在创建时**锁定当前与参考
权重的版本快照**（引用计数 pin），训练步、参考同步与权重 PUT **在途均不被拦截**，
也不会改变任务打分所用的权重；任务关闭后释放 pin，无引用的旧权重数组即被回收。

#### 建任务

```http
POST /api/v1/preference-tasks
Content-Type: application/json

{
  "beta": 1.0,                 // 必填，有限且 > 0
  "threshold": 0.2,            // 必填，有限且 >= 0（入选分差门槛）
  "prompt_ids": [0, 1],        // 各提示；与 candidate_ids 组合为每提示候选集
  "candidate_ids": ["a", "b", "c"]   // 每个提示至少 2 个候选号
}
```

也支持逐提示声明不同候选集：

```json
{"beta": 1.0, "threshold": 0.2,
 "prompts": [{"prompt_id": 0, "candidate_ids": ["a", "b"]},
             {"prompt_id": 1, "candidate_ids": [7, 8, 9]}]}
```

* 候选号为 int 或 str，同提示内唯一；`201` 返回服务端生成的 `task_id`
  （也可自带非空 `task_id`，重复 → `409 conflict`）。
* 权重未初始化 → `409 weights_not_initialized`；β 非正、门槛为负、候选不足 2、
  提示/候选重复 → `400 invalid_input`。

#### 送微批（前缀 / 续写，可乱序、可拆批）

```http
POST /api/v1/preference-tasks/{tid}/batches
{"items": [
  {"prompt_id": 0, "kind": "prefix",
   "h": [[...]], "token_ids": [..], "mask": [..]},
  {"prompt_id": 0, "candidate_id": "a", "kind": "continuation", "seq_index": 0,
   "h": [[...]], "token_ids": [..], "mask": [..]},
  {"prompt_id": 0, "candidate_id": "a", "kind": "continuation", "seq_index": 1, ...}
]}
```

* **前缀**：`kind="prefix"`（可省略 `candidate_id`，即该提示所有候选共享的前缀；
  也可带某个 `candidate_id` 只发给该候选）。
* **续写**：`kind="continuation"`，必须带 `candidate_id` 与从 0 起、连续的
  `seq_index`；可乱序到达，收齐 `0..k-1` 且前缀已到才算该候选完成。
* 每个块必须含至少一个有效位（`mask=1`）；零掩码位不参与任何计算，增删不影响结果。
* 回复字段沿用 §3.4 的全部别名（`h/hidden/...`、`token_ids/tokens/...`、
  `mask/attention_mask/...`，以及 `positions` 简写与内联写法）。
* **同内容重传单计**：同 `(提示, 候选, 序号)` 内容指纹一致计 `duplicates`；
  内容冲突 → `409 conflict`，形状/词号/掩码非法或对号未声明 → `400 invalid_input`，
  均为整批事务回滚、原态不变。
* 块在到达时即对锁定权重打分并**丢弃原始隐向量**，只保留标量累加器与指纹，
  因此续写先于前缀全部送达也不缓存 128 MiB 原始数据。

#### 候选分与配对

候选 `c` 的分（分母为**整条回复**＝前缀＋续写的总有效位数）：

```
score(c) = β · ( S_cur(前缀 + 续写_c) − S_ref(前缀 + 续写_c) ) / 总有效位数
```

提示下所有候选收齐后：按**分降序**排序，同分按**候选号升序**（int 先于 str），
取排序后的**首尾两两配对**；候选数为奇数时正中的一个不配对。仅当

```
score(首) − score(尾) ≥ threshold
```

时该对入选（首为胜方 winner、尾为败方 loser）。拆批、换序、重传或增删零掩码位
都不改变候选分与入选对（浮点求和顺序差异 ≤ 1e-6）。

#### 查询与关闭

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/preference-tasks` | 全部任务摘要 |
| GET | `/api/v1/preference-tasks/{tid}` | 任务详情：每候选分、有效位、已收序号、入选对 |
| GET | `/api/v1/preference-tasks/{tid}?prompt_id=p` | 只看某提示 |
| POST | `/api/v1/preference-tasks/{tid}/close` | 关闭并释放该任务 pin（旧权重无引用即回收） |

详情中每个候选返回 `score / score_cur / score_ref / n_valid / complete /
prefix_received / received_indices`；每个提示返回 `selected_pairs`
（含 `winner_candidate_id / loser_candidate_id / winner_score / loser_score /
score_diff`）与 `unpaired_candidate_ids`。对已关闭/未知任务操作 → `404 not_found`。
`/api/v1/state` 额外给出 `preference_tasks_open` 与 `weight_pins`（被钉住的
不同权重版本数）。

### 3.9 状态码与拒收矩阵（补充）

| 情形 | 状态 | error code | 状态是否改变 |
|---|---|---|---|
| 偏好任务在途时训练步 / 同步参考 / 改权重 | 200 | — | 允许（任务用锁定快照） |
| β ≤ 0 / 门槛 < 0 / 候选 < 2 / 对号重复 | 400 | `invalid_input` | 否 |
| 块形状/词号/掩码非法、无有效位、序号缺失、对号未声明 | 400 | `invalid_input` | 否（整批回滚） |
| 同序号内容冲突 / 批内冲突 / 重复 task_id | 409 | `conflict` | 否（整批回滚） |
| 二进制截断 / 魔数错 / 读超时 | 400 | `invalid_input` | 否（连接关闭） |
| 未知/已关闭任务，或对其送批/关闭 | 404 | `not_found` | — |

## 4. DPC1 / DPC2 二进制微批协议（流式，省内存）

`POST .../batches` 带 `Content-Type: application/octet-stream` 即按二进制解析。
训练微批用 **DPC1**（小端）：

```
header : "DPC1" | u8 version=1 | u8 dtype_code | u8 reserved=0 | u8 flags=0
       | u32 num_pairs
per pair:
  i64 pair_id
  chosen  : i32 T | i32 D | T*D floats(dtype) | i32[T] token_ids | u8[T] mask
  rejected: same
dtype_code: 0 = float32(<f4>), 1 = float64(<f8>)
```

偏好造对微批用 **DPC2**，逐项流式读取、即算即弃：

```
header : "DPC2" | u8 version=1 | u8 dtype_code | u8 reserved=0 | u8 flags=0
       | u32 num_items
per item:
  i64 prompt_id | i64 candidate_id (F_NOCAND 时忽略) | i64 seq_index (前缀=-1)
  | u8 item_flags | reply: i32 T | i32 D | T*D floats | i32[T] token_ids | u8[T] mask
item_flags: bit0 F_PREFIX=前缀, bit1 F_NOCAND=提示级共享前缀(无候选号)
```

服务端**逐项/逐对流式读取、逐块计算**，不缓存整个请求体；Python 客户端可用
`dpo_coordinator.binary.encode_batch`（DPC1）或 `encode_pref_items`（DPC2）编码。
截断/魔数错返回 `400` 并关闭该 keep-alive 连接；服务端另有 `DPO_SOCKET_TIMEOUT`
（默认 120s）兜底，避免声明了 Content-Length 却发不满的客户端永久占用线程。

## 5. 验证

| 脚本 | 作用 | 结果 |
|---|---|---|
| `python -m dpo_coordinator.selftest` | 锚点数值、有限差分梯度、状态机拒收、拆批/换序/重传/掩码不变性、偏好造对锚点/回滚/钉权 | 全过 |
| `python3 tests/verify_anchor.py` | 黑盒 HTTP 复现题面两步锚点（可 `--base-url http://127.0.0.1:8080` 打 Compose） | 通过，loss=0.21382493、W[0,1]=0.83912493 |
| `python3 tests/verify_lifecycle.py` | 36 项 HTTP 契约/拒收/不变性/二进制/18 线程并发去重 | 全过 |
| `python3 tests/verify_pref_anchor.py` | 偏好造对锚点：首步后 β=1/门槛 0.2 建任务，次步提交+同步参考后败方前缀、胜方 a 与两段胜方 b | 通过，b 胜 a 败，分 -0.716890 / -0.477927（差 ≤1e-5） |
| `python3 tests/verify_pref_lifecycle.py` | 偏好任务 44 项：校验、乱序/拆批/重传/零掩码不变性、配对排序/门槛、DPC2、在途训练、钉权释放 | 全过 |
| `python3 tests/verify_pref_scale.py` | 4096×64、512 提示各 3 候选、256 长续写**先于前缀**送达、128 MiB 限制与独立对账 | **通过**：峰值 `ru_maxrss≈57 MiB`；候选分与独立计算逐位一致 |
| `python3 tests/verify_scale.py` | 4096×64、512 对、长 512、float32 二进制微批（8 对/批）、RSS<128MiB、与独立梯度对账 | 通过（见下） |
| `bash scripts/verify_all.sh` | 依次跑除全量规模外的套件（含偏好快速套件） | — |

全量规模（评测机 2 CPU 配额、f32 分块 1024、64 个微批、`lr=1e-3`）：
服务峰值 `ru_maxrss` **94.98 MiB**（< 128 MiB 上限，稳态 VmRSS 约 58 MiB）；
脚本端到端 302s 中约一半时间是测试进程在本地用同一数学库做独立梯度对账，
服务端每个 8 对微批的 HTTP 处理仅约 0.65–1.3s。提交权重与独立流式累计
梯度 `allclose`（最大绝对差 `1.2e-11`）。`--quick` 为 32 对/长 64 的冒烟。

偏好造对全量规模（4096×64、512 提示 ×3 候选、256 长续写，且 1536 个续写块
**全部先于** 512 个前缀块送达）：原始续写载荷 96 MiB、前缀 32 MiB，服务端逐块
打分即弃，实测峰值 `ru_maxrss` **≈57 MiB**、稳态 VmRSS ≈43 MiB（< 128 MiB）；
候选分与测试进程用同一数学库的独立计算最大差 `0.0`，入选对完全一致。

对已启动的 Compose 服务跑黑盒：

```bash
python3 tests/verify_anchor.py        --base-url http://127.0.0.1:8080
python3 tests/verify_lifecycle.py     --base-url http://127.0.0.1:8080
python3 tests/verify_pref_anchor.py   --base-url http://127.0.0.1:8080
python3 tests/verify_pref_lifecycle.py --base-url http://127.0.0.1:8080
python3 tests/verify_scale.py         --base-url http://127.0.0.1:8080 --no-check-gradient
python3 tests/verify_pref_scale.py    --base-url http://127.0.0.1:8080
```

（测试客户端 `tests/dpo_client.py` 仅用标准库；二进制/规模脚本需要 NumPy。）

## 6. 目录结构

```
dpo_coordinator/
  __init__.py      # 包版本 + cgroup 感知的 BLAS 线程配置
  __main__.py      # python -m dpo_coordinator 入口
  math_core.py     # 稳定 log-softmax、回复分、DPO 损失、分块解析梯度、双权重评分、指纹
  binary.py        # DPC1（训练微批）/ DPC2（偏好造对）流式二进制编解码
  store.py         # Coordinator 状态机、引用计数权重注册表、批事务、去重/拒收
  preference.py    # 偏好造对任务：锁权快照、流式即算即弃、候选分、首尾配对
  server.py        # ThreadingHTTPServer 路由与 HTTP 映射、/debug/rss、socket 超时兜底
  selftest.py      # 进程内自检
tests/
  dpo_client.py          # 纯标准库客户端 + 子进程启动器
  verify_anchor.py       # 题面锚点黑盒
  verify_lifecycle.py    # 契约/拒收/不变性/并发
  verify_scale.py        # 4096x64 / 512 对 / 512 长 / 128MiB
  verify_pref_anchor.py    # 偏好造对锚点黑盒（-0.716890 / -0.477927）
  verify_pref_lifecycle.py # 偏好任务契约/不变性/DPC2/在途训练/钉权
  verify_pref_scale.py     # 4096x64 / 512 提示×3 候选 / 续写先到 / 128MiB
scripts/run_local.sh  scripts/verify_all.sh
vendor/            # 离线 NumPy wheel（Docker 构建兜底）
Dockerfile  docker-compose.yml  requirements.txt  .dockerignore
```

## 7. 设计要点与权衡

* **冻结参考**：参考权重只在空闲时经 `sync-reference`（或显式 PUT）改变；
  开步期间任何权重写操作都被拒绝，从协议层面杜绝“步内换参考撕裂同步”。
* **偏好任务不拦训练、锁权不丢旧版**：权重经引用计数注册表管理，建偏好任务时
  pin 住当前/参考版本（同数组 id 共享计数）；训练提交、参考同步、权重 PUT 都以
  新数组替换 live 引用，在途偏好任务始终对锁定快照打分且互不阻塞；任务关闭释放
  pin，最后一个引用消失后旧数组才被回收。
* **单计与幂等**：对号/块序号在开任务时固定；内容指纹 + 锁内检查使重传同内容
  只计一次，冲突即整批拒绝；两类微批都是事务，保证“拒收保原状”。
* **顺序无关**：每对梯度、每块回复分都独立计算后按 float64 标量累加，拆批/换序
  只改变浮点结合顺序（实测 ~1e-19，验收差 ≤1e-6）；零掩码位在索引阶段即剔除，
  增删不影响结果，候选分分母只数整条回复的有效位。
* **配对确定性**：分降序、同分候选号升序（int 先于 str）后首尾配对，奇数候选
  正中留空；分差达门槛才入选。
* **内存**：不保存任何原始隐向量；训练微批到达即算完梯度入累加器，偏好块到达即
  对双权重打分后丢弃，只留标量与 16 字节指纹；数学按位置分块，`(chunk,V)`
  临时数组有界；DPC1/DPC2 流式解析；服务基线 RSS 约 36–45 MiB，两类满规格
  峰值均 < 128 MiB（偏好造对场景实测 ≈57 MiB）。
* **并发**：`ThreadingHTTPServer` + 单把可重入锁保护状态合并；数学在锁内
  使用权重引用，提交以新数组替换权重，在途读者不会看到半步更新。
* **坏客户端兜底**：`DPO_SOCKET_TIMEOUT`（默认 120s）在请求体发不满/截断时
  解除线程阻塞，返回 400 并关闭该 keep-alive 连接，避免连接错位与线程泄漏。
