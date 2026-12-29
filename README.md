# EduDesk 客服知识库问答助手

为虚构的在线教学产品「云课台」设计的客服内部工具。目标是让客服查规则和操作步骤、核对原文、复制回复。有依据才答，缺少依据时明确说“不知道”。不接入真实账号、订单或权限系统。

**当前进度 · 第二阶段**　FastAPI 已能加载版本化知识包，支持多级文档解析、可选事实复核、增量向量化和受限上下文展开。当前提供健康检查与离线检索验证。问答 API 和前端工作台尚未实现。参见[第一阶段模型验证](docs/phase-1.md)和[第二阶段维护与实测](docs/phase-2.md)。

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

## 测试与模型验证

日常开发运行以下离线检查。测试使用临时配置和模拟 HTTP 响应，不需要真实密钥。

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check backend
.venv/bin/python -m ruff format --check backend
```

加载同版五篇手册后可执行 `.venv/bin/python -m backend.compare_chunks`，离线对比切分及父子片段展开。额外指定 `--live-vectors` 才会向量化五道固定模拟题。

真实模型检查会发送固定的模拟短文本，消耗额度或产生费用。先核对模型访问权限、各自的计费与预算，再按需选择一条命令。`all` 包含前两项。退出码 0 表示所选检查通过，1 表示检查失败，2 表示参数或配置有误。

```bash
.venv/bin/python -m backend.check_models --live chat
.venv/bin/python -m backend.check_models --live embedding
.venv/bin/python -m backend.check_models --live all
```

## 代码与设计

- [服务入口](backend/app/main.py) 和 [配置读取](backend/app/config.py) 负责应用启动及探针。
- [模型客户端](backend/app/models.py) 负责生成、向量化、响应校验、用量和错误分类。[真实检查脚本](backend/check_models.py) 只核对固定样例。
- [五篇模拟手册](knowledge/articles/) 是知识来源。[事实表](knowledge/facts.csv) 仅用于部分规则的附加校验。未标注的文档照常入库。
- [知识构建模块](backend/app/knowledge/) 将原文章节、检索片段、向量矩阵和事实定位保持在同一版本。[维护命令与回归记录](docs/phase-2.md)说明如何修订和复核。
- [业务需求与验收](docs/requirements.md) · [技术方案](docs/technical-design.md) · [详细设计与开发计划](docs/detailed-design.md) · [跨文档问答案例](docs/rag-walkthrough.md)
