# EduDesk · 客服知识库问答工作台

[在线体验](https://www.modelscope.cn/studios/Guanyk/EduDesk?mode=full) · [30 题回归报告](docs/final-evaluation.md) · [架构设计](docs/technical-design.md) · [本地运行](docs/runbook.md) · [部署与回滚](docs/deployment.md)

EduDesk 帮助在线教学软件的客服查询产品规则、核对原文、复制客户可读的回复。演示使用虚构产品「云课台」的五篇模拟手册。**请勿输入真实客户资料。** 问题会发给百炼处理，免费实例可能需要唤醒，访客共享提问额度。

## 点击首页卡片体验四种问答

在「精选问答体验」中点击问题即可实时查询，回复下方可切换场景。每次提问都走相同的问答接口，实际措辞和引文可能变化。点击「更多示例」可按业务分类浏览另外 12 个问题。也可直接阅读[四题实测答复和出处](docs/featured-examples.md)。

| 场景 | 问题 | 建议核对 |
| --- | --- | --- |
| 单条知识问答 | 排课预览里有一节教师冲突，能先发布其他课吗？ | 对照[排课注意事项](knowledge/articles/lessons.md#L56)，看回复是否先回答能否发布，再说明取消勾选与检查通过两个条件 |
| 多条知识综合 | 同学说听不到我，但麦克风是绿色的。怎么确认声音传过去了？ | 逐个点击引文，核对[图标含义](knowledge/articles/audio.md#L23)、[设备检测](knowledge/articles/audio.md#L17)与[回教室试听](knowledge/articles/audio.md#L41) |
| 知识不足拒答 | 课程回放可以保存多久？ | [回放手册](knowledge/articles/replay.md)只说明操作和权限。回复应明确说不知道，不给出天数或无关引文 |
| 条件推理 | 基础版一个班已有59名学生和2位老师，还能再加1名学生吗？ | 对照[班额规则](knowledge/articles/plans.md#L17)，确认教师不计入，加入后正好 60 名。可把已有学生改为 60 名再试 |

也可以在「更多示例 → 回放与权限」选择「在电脑上怎么看回放？能保存多久？」查看部分可答的情况。复制会保留未知项，移除内部编号。

页面右侧可核对文档标题、章节、版本和行号。展开「查询详情」查看检索轮数、耗时和 Token 用量。可以修改问题重提，每次独立处理。系统无法核实具体的账号、授权或订单。

## 从证据到回复

1. **构建知识包。** 按操作任务和文档结构切分 Markdown，保留父节、限定条件与原文行号。按内容和向量配置复用未变化的向量。关键规则可另加[业务事实](knowledge/facts.csv)，普通手册可以不标注。
2. **一次检索，最多一次补查。** FastAPI 拆分子问，融合 BM25 与 NumPy 向量检索。后端根据缺失依据、来源范围和预算决定是否补查。模型只能在当前知识版本中选证。
3. **逐项核验。** A4 核对引文、数字、条件及跨子问的权限依赖。证据足够但改写不稳时可回退原文，证据不足时追问或保留未知。人工仍需核实答复是否覆盖全部问题。

详见[跨文档案例](docs/rag-walkthrough.md)、[模块与接口](docs/detailed-design.md)和[客服需求](docs/requirements.md)。前端使用 Vue 3、TypeScript 与 Vite，后端使用 Python 3.12、FastAPI 和 SQLite。创空间采用单实例 Docker 镜像。

## 30 题回归

| 版本 | 整题正确 | 逐项引用充分 | 必引原文齐全 | 应拒答且正确拒答 | 可直接复制 | 中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2 | 23/30 | 52/52 | 17/20 | 6/6 | 9/30 | 1163.5 ms |
| A3 | 22/30 | 35/41 | 18/20 | 6/6 | 9/30 | 1031.5 ms |
| A4 首轮 | 18/30 | 33/34 | 15/20 | 6/6 | 10/30 | 996.5 ms |
| **A4 复验** | **25/30** | **41/41** | **18/20** | **6/6** | **14/30** | **963 ms** |

逐项引用只计算实际给出的结论。A4 复验的 5 道错题涉及手机投票、协作教师权限、回放入口、变更意图和排课前提。相同题集参与过调试，分数来自离线 AI 盲评与复核，不能外推到真实客服工单。参见[逐题结果和失败原因](docs/final-evaluation.md)、[A3 独立审核实验](docs/phase-6-full.md)和[A4 开发样例](docs/phase-6-a4.md)。

## 运行与验证

在仓库根目录执行。以下命令只需要 Python 3.12，安装依赖后可以离线测试和复算，**无需模型密钥**。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
.venv/bin/python -m backend.eval_final
```

启动真实问答还需 Node.js 24 和百炼模型访问权限。根据 [.env.example](.env.example) 在本机创建 `.env`，配置 `DASHSCOPE_API_KEY`、`LLM_MODEL` 和 `LLM_BASE_URL`。凭据只放服务端。仓库不包含生成的向量包。

```bash
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
.venv/bin/python -m backend.build_knowledge --check --max-input-bytes 20000
```

先核对预检结果和模型费用。首次建库的 `--live` 会调用向量服务，提交问题也会产生模型用量。已有有效知识包可跳过第一行。

```bash
.venv/bin/python -m backend.build_knowledge --publish --live --max-input-bytes 20000
.venv/bin/python -m backend.build_knowledge --verify
EDUDESK_VARIANT=A4 .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

打开[本地工作台](http://127.0.0.1:8000/)或[接口文档](http://127.0.0.1:8000/docs)。服务版本从进程环境读取，省略时默认 A1。详见[模型配置、更新知识与排障](docs/runbook.md)。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| [backend/app](backend/app) | 问答接口、模型适配、检索、引用校验、用量和限额 |
| [knowledge](knowledge) | 模拟文档、关键业务事实及来源 |
| [frontend](frontend) | 客服工作台与交互测试 |
| [backend/tests](backend/tests) | 知识构建、证据、接口、发布与归档测试 |
| [evals](evals) | 冻结问题、模型答复、逐题评分与汇总 |
| [docs](docs) | 架构、设计决策、历次实验及交付记录 |

公开演示限每题 300 字、全站累计 100 次，含验收和失败请求。单机计数依赖持久卷。正式接入真实客户资料前仍需落实身份验证、数据权限、隐私与多实例配额管理。
