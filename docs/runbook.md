# 本地运行与排障

[系统架构](technical-design.md) · [接口约定](detailed-design.md) · [最终回归](final-evaluation.md) · [魔搭部署](deployment.md)

以下命令从仓库根目录执行，使用 Python 3.12、Node.js 24 和类 Unix 终端。只想核对评测结果可在安装 Python 依赖后直接跳到第 4 节，不需要密钥或知识包。

## 1. 安装依赖

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip check
npm --prefix frontend ci
npm --prefix frontend run build
```

已有符合版本要求的虚拟环境可跳过第一行。前端产物在 `frontend/dist`，FastAPI 启动时检测并挂载该目录。需要热更新时，保持后端在 8000 端口运行，另开终端执行 `npm --prefix frontend run dev`，访问 [Vite 开发页](http://127.0.0.1:5173/)。

## 2. 配置模型并准备知识包

参照 [配置样例](../.env.example)，将 `DASHSCOPE_API_KEY`、`LLM_MODEL`、`LLM_BASE_URL` 写入本机根目录 `.env` 或注入服务端进程环境。进程环境优先。地址应为可信的 HTTPS 兼容接口根地址。凭据需有两个模型的权限。不要将密钥写入前端、命令行参数、日志或 Git。

当前模拟评测使用 `qwen4-35b-a3b`，向量模型 `EMBEDDING_MODEL` 默认 `qwen3.7-text-embedding`，`EMBEDDING_DIMENSIONS` 默认 1024。文档与问题共用向量模型和维度。模型权限、地区和各自额度请在提供方确认。生成免费额度不自动覆盖向量费用。

**首次从源码构建。** Git 不包含本地知识包。先做只读预检，读取模型配置但不访问百炼。

```bash
.venv/bin/python -m backend.build_knowledge --check --max-input-bytes 20000
```

随仓库提供的模拟资料应有 5 篇文档、37 个片段和 8 条事实。核对 `simulated_only`、`new_vectors`、`planned_calls` 和 `within_limit`。只在接受向量费用后执行以下命令。上限约束新增文本的 UTF-8 字节数，实际费用按服务方计费。

```bash
.venv/bin/python -m backend.build_knowledge --publish --live --max-input-bytes 20000
```

**已有知识包。** 可直接重载校验。该命令无需密钥，应能看到 `shape` 为 `[37, 1024]`、`facts` 为 8、`calls` 为 0。

```bash
.venv/bin/python -m backend.build_knowledge --verify
```

**更新资料。** 修改 [模拟手册](../knowledge/articles)时同步提高文档版本，并复核相关的 [facts.csv](../knowledge/facts.csv)。标注失效时先人工核对含义、适用范围和行号，再按[维护流程](phase-2.md)对相应章节执行 `--review`。移除事实需逐项核对 `--confirm-removed`。不要直接编辑发布包。

重新执行预检。若 `new_vectors=0`，可用 `.venv/bin/python -m backend.build_knowledge --publish` 复用全部向量。否则须重新确认用量后才给发布命令加 `--live`。每次成功发布都会分配新 `kb_version`，重启服务后生效。切换前保留上个完整可用包，恢复时要同时核对清单和指针。

## 3. 启动与验收

```bash
EDUDESK_VARIANT=A4 .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

`EDUDESK_VARIANT` 从**进程环境**读取，写在 `.env` 里不会切换版本。省略时默认 A1，设为 `A2` 可对照补查版。以下探针不会调用模型。

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/healthz
curl --fail --silent --show-error http://127.0.0.1:8000/readyz
```

存活返回 `ok`，就绪返回 `ready`。两者都不验证云端凭据、余额或模型权限。打开[本地工作台](http://127.0.0.1:8000/)。提交问题或点击示例会向模型服务传输文本，可能计费。只用模拟数据，脱敏规则无法识别全部个人信息。

| 模拟问题 | 应核对的行为 |
| --- | --- |
| 基础版一个班已有 59 名学生，还能再加 1 名吗？ | 依据班额上限判断，并保留计算条件。打开引用核对套餐 |
| 回放能保存多久？ | 明确不知道，不能用课程有效期替代回放保存期限 |
| 在电脑上怎么看回放？能保存多久？ | 给出带前提的查看路径，未知项仍保留在复制文本里 |

这些是人工验收点。抽样不能代替完整回归。通过 `POST /api/v1/ask` 提交时仅传 JSON 字段 `question`。在结果中核对 `diagnostics.variant`、`kb_version`、`parts[].claims[].refs` 和对应 `sources[].id`，复制使用 `copy_text`。

## 4. 离线测试与复算

安装依赖后，下列检查不请求百炼。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check backend
.venv/bin/python -m ruff format --check backend
npm --prefix frontend test
npm --prefix frontend run build
```

仅复算归档时运行下列 Python 命令即可。

```bash
.venv/bin/python -m backend.eval_final
.venv/bin/python -m backend.eval_report
.venv/bin/python -m backend.eval_a4
```

- `eval_final` 使用[最终归档](../evals/final)复算 A2、A3、A4 的 [30 题回归](final-evaluation.md)。
- `eval_report` 复算[早期的 A2、A3 和两种审核策略](phase-6-full.md)。`eval_a4` 默认仅校验[七道开发题](phase-6-a4.md)。
- 复算不会重新生成回答。历史脚本 `eval_full` 和 `eval_a4` 的真实调用路径会核对原始快照 ID、模型及题集。重新构建即使内容未变也会取得新 ID，无法用它直接重跑那批历史实验。不要手改版本来绕过检查。

## 5. 排障

| 现象 | 先检查什么 |
| --- | --- |
| API 可访问，首页 404 | 先编译前端，确认 `frontend/dist/index.html` 存在，再重启服务 |
| `/healthz` 正常但 `/readyz` 返回 503 | 先运行 `--verify`。检查配置字段、向量模型和维度、构建规则版本。公开模式还需运行目录可写 |
| HTTP 422 | 问题去空白后需 1～1,000 字符，公开模式最多 300 字符。一次拆分超过 32 个子问时分次提交 |
| HTTP 429 | `rate_limited` 表示并发或频率受限，稍后重试。`demo_limit` 表示累计名额用尽，等待不会自动恢复 |
| HTTP 502 | 核对请求对应的 `schema` 或 `error` 阶段。可能是模型输出结构、引用编号或向量形状不合法 |
| 提问时 HTTP 503 | `budget_exhausted` 可尝试拆问。`unavailable` 要检查就绪状态、服务端错误类别、模型权限与剩余额度 |
| HTTP 504 | 检查向量、生成和补查阶段耗时。问答处理超时 30 秒，补查另有从问答开始计时的 12 秒预算 |
| HTTP 200 但答非所问 | 先检查各子问的原文行是否能证明结论。再区分召回缺失、条件不符、原文回退和补查无新增证据 |

默认诊断库为 `runtime/traces.sqlite3`。安装了 SQLite 命令行工具时，可以只读查看最近几次受理的请求。

```bash
sqlite3 -readonly runtime/traces.sqlite3 \
  'SELECT request_id, kb_version, prompt_version, status, reason_code, elapsed_ms FROM requests ORDER BY created_at DESC, rowid DESC LIMIT 5'
```

按 `request_id` 关联 `stages`，依 `seq` 查看 `name`、`elapsed_ms`、`details_json`。重点查看 `retrieval` 的候选排名、`evidence` 的正文坐标、`validation` 的引用和回退原因、`result` 的补查停止原因。时间可能包含下游调用，不能把所有阶段毫秒数简单相加。诊断不保存完整问题或模型草稿，无法从中还原原始对话。

**公开模式。** `EDUDESK_PUBLIC=1` 启用单进程限流与累计名额。默认并发 2、全站每分钟 10 次，`EDUDESK_MAX_ASKS` 默认累计 100 次，失败或超时不返还。`EDUDESK_RUNTIME_DIR` 应指向可写持久目录，保存诊断库和 `demo-quota.sqlite3`。不要删除计数库或通过多进程绕开限额。部署、存储和回滚步骤见[部署说明](deployment.md)。
