# EduDesk 客服知识库问答助手

为虚构的在线教学产品「云课台」设计的客服内部工具。目标是让客服查规则和操作步骤、核对原文、复制回复。有依据才答，缺少依据时明确说“不知道”。不接入真实账号、订单或权限系统。

**[在线体验 EduDesk](https://www.modelscope.cn/studios/Guanyk/EduDesk?mode=full)** · [魔搭创空间](https://www.modelscope.cn/studios/Guanyk/EduDesk) · [部署、回滚与线上验收](docs/deployment.md)

线上使用 A2 和模拟资料，访客共享演示额度，请勿输入真实客户信息。可先试「转交课程后，新老师能下载历史回放吗？」，点击数字核对原文，再试「回放能保存多久？」观察资料不足时的答复。免费实例空闲后可能需要等待唤醒。

**当前进度 · A4 本机实验**　[条件推理、跨子问验证与 7 题实测](docs/phase-6-a4.md)。用 `EDUDESK_VARIANT=A4` 可在本机体验，线上保持 A2。

**前期四组评测**　[30 题交互报告](evals/phase-6/full/preview.html)可在本地浏览器离线打开，按首次使用的 18 题、已用的 12 题或全部题目查看真实回复、引用和时延。[完整评测分析](docs/phase-6-full.md)比较 A2、A3、选择性审核和全量审核。线上仍运行 A2。前期探索见[八题试验](docs/phase-6-pilot.md)。

客服工作台已接入 FastAPI，支持逐句查看原文、纯文本复制、修改问题、最近提问与诊断详情。A2 支持一次受控补查，可与 A1 单轮方案独立运行。参见 [A2 与客服工作台实测](docs/phase-4-5.md)、[P0 优化与独立验证](docs/phase-3-p0.md)、[第二轮对照与回退分析](docs/phase-3-round-2.md)、[A1 方案与实测](docs/phase-3-a1.md)、[A0 基线](docs/phase-3.md)、[索引维护](docs/phase-2.md)和[模型验证](docs/phase-1.md)。

## 已配置环境快速体验

本机安装 Python 3.12 与 Node.js 24。已有虚拟环境、模型配置及有效知识包时，在项目根目录执行以下命令。前端首次安装需要访问 npm。已有依赖和构建产物时只需最后一行。

```bash
npm --prefix frontend ci
npm --prefix frontend run build
EDUDESK_VARIANT=A2 .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

打开 [EduDesk 工作台](http://127.0.0.1:8000/)，点击示例会直接调用模型。只使用模拟问题。服务启动前请先构建前端，FastAPI 仅挂载 `frontend/dist`。省略命令中的 `EDUDESK_VARIANT=A2` 运行默认 A1。版本开关从进程环境读取。需要热更新时，保持后端运行并另开终端执行 `npm --prefix frontend run dev`，访问 [开发服务](http://127.0.0.1:5173/)。

## 本地运行

在仓库根目录执行。使用 Python 3.12，已有虚拟环境可跳过第一行。锁文件包含测试与格式检查依赖。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip check
```

通过进程环境变量或根目录 `.env` 配置服务。首次配置可参考 [.env.example](.env.example)，已有配置请保留。进程环境变量优先。不要把密钥写进前端、日志或版本库。

| 变量 | 用途 |
| --- | --- |
| `DASHSCOPE_API_KEY` | 必填。两个模型共用的百炼服务端凭据 |
| `LLM_MODEL` | 必填。当前验证使用 `qwen4-35b-a3b` |
| `LLM_BASE_URL` | 必填。模型所在地域的 HTTPS 兼容接口根地址 |
| `EMBEDDING_MODEL` | 默认 `qwen3.7-text-embedding` |
| `EMBEDDING_DIMENSIONS` | 默认 1024。更改模型或维度后须重新构建索引 |

### 首次构建和启动

Git 不跟踪本地生成的 `artifacts/knowledge/`。已有知识包时可直接执行 `--verify`。首次构建先运行 `--check`，核对资料、待生成数量和输入规模。检查只读取本地文件。

```bash
.venv/bin/python -m backend.build_knowledge --check
```

仅在确认用量与预算后执行下一条命令。它会向百炼发送新增或变化的模拟检索文本，可能按量计费。去掉 `--live` 时，若不能复用全部向量就会停止。字节限制控制输入规模，账单取决于模型和 Token 用量。

```bash
.venv/bin/python -m backend.build_knowledge --publish --live --max-input-bytes 20000
```

完成后可离线校验并启动服务。

```bash
.venv/bin/python -m backend.build_knowledge --verify
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

打开 [存活检查](http://127.0.0.1:8000/healthz) 或 [就绪检查](http://127.0.0.1:8000/readyz)。服务启动与探针不会调用模型。配置或知识包缺失、损坏、模型与索引不匹配时，`/healthz` 返回 200，`/readyz` 返回 503。就绪后两者均返回 200。修改配置或切换快照后重启服务。就绪检查无法判断远端权限或余额。

## 调用问答接口

服务就绪后打开 [API 文档](http://127.0.0.1:8000/docs)，或在另一终端执行下面的命令。知识问题会发送给已配置的百炼模型，可能产生费用。演示仅使用模拟问题，不要输入真实客户信息。

```bash
curl --request POST http://127.0.0.1:8000/api/v1/ask \
  --header 'Content-Type: application/json' \
  --data '{"question":"专业版支持分组讨论吗？每个小组最多可以安排几名学生？"}'
```

按 `parts[].claims[].refs` 核对 `sources` 中同编号的原文，复制给客户只用 `copy_text`。个案可以附自查指引，仍然属于未知。本地 `runtime/traces.sqlite3` 按 `request_id` 查排名、耗时与用量。错误回复不可复制。详见[接口、诊断与验证样例](docs/phase-3.md)。

## 测试与模型验证

日常开发运行以下离线检查。测试使用临时配置和模拟 HTTP 响应，不需要真实密钥。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check backend
.venv/bin/python -m ruff format --check backend
npm --prefix frontend test
npm --prefix frontend run build
```

加载同版五篇手册后可执行 `.venv/bin/python -m backend.compare_chunks`，离线对比切分及父子片段展开。额外指定 `--live-vectors` 才会向量化五道固定模拟题。

真实模型检查会发送固定的模拟短文本，消耗额度或产生费用。先核对模型访问权限、各自的计费与预算，再按需选择一条命令。`all` 包含前两项。退出码 0 表示所选检查通过，1 表示检查失败，2 表示参数或配置有误。

```bash
.venv/bin/python -m backend.check_models --live chat
.venv/bin/python -m backend.check_models --live embedding
.venv/bin/python -m backend.check_models --live all
```

A0 单轮问答实测命令为 `.venv/bin/python -m backend.check_qa --live`。它经本地 FastAPI TestClient 顺序发送十道固定模拟题，向量与生成均使用真实服务，遇到 HTTP 错误立即停止。运行前请确认已有知识包、额度及预算。日常 pytest 不触发这些请求。

使用以下命令离线校验独立题集并复算 P0 的 AI 试评。真人评审可另存[空白盲评表](evals/phase-3/p0/ratings.csv)。未收齐评分时直接可复制率留空。新题首次成绩、修复后单题复测和保留集的边界见 [P0 评测说明](docs/phase-3-p0.md)。

```bash
.venv/bin/python -m backend.check_probe
.venv/bin/python -m backend.copy_eval report evals/phase-3/p0/answers.jsonl evals/phase-3/p0/ai-review.csv
```

运行 `.venv/bin/python -m backend.eval_report` 可从[四组实测档案](evals/phase-6/full/)离线复算最新结果，无需模型额度。30 题现已全部用于评测，后续用于回归测试。

## 代码与设计

- [服务入口](backend/app/main.py) 和 [配置读取](backend/app/config.py) 负责应用启动及探针。
- [模型客户端](backend/app/models.py) 负责生成、向量化、响应校验、用量和错误分类。[真实检查脚本](backend/check_models.py) 只核对固定样例。
- [五篇模拟手册](knowledge/articles/) 是知识来源。[事实表](knowledge/facts.csv) 仅用于部分规则的附加校验。未标注的文档照常入库。
- [知识构建模块](backend/app/knowledge/) 将原文章节、检索片段、向量矩阵和事实定位保持在同一版本。[维护命令与回归记录](docs/phase-2.md)说明如何修订和复核。
- [业务需求与验收](docs/requirements.md) · [技术方案](docs/technical-design.md) · [详细设计与开发计划](docs/detailed-design.md) · [跨文档问答案例](docs/rag-walkthrough.md)
