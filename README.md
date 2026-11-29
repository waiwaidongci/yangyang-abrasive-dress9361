# 砂轮修整首件复验分流

青砧精磨班组，在每轮砂轮修整后测量首件，质量员独立签字。 修整批次、历史首件结果、待核首件工序读数。

- 平均准确率忽略误放行代价
- 同一修整批同时参与训练和校验会高估模型
- 硬限制和模型边界由班组手工交叉判断

质量人员按工序超限、模型拦截、边界复验、候选签字分流。

## 模型与模块

算法为 代价加权线性 SVM。主要业务模块为首件测量、代价配置、复验单。合成测量不用于工艺参数设定，候选仍须独立签核。

## 启动与接口

业务入口为 FastAPI JSON 与 CSV。`/api/openapi.json` 提供接口契约，`/api/spec` 提供本项目列名、参数范围和请求示例参数。

| 服务 | 作用 | 本机映射 |
|---|---|---|
| gateway | Nginx API 反向代理 | `127.0.0.1:18463` |
| backend | FastAPI 认证、台账、运行和审计 | `127.0.0.1:19463` |
| worker | 顺序处理分析任务并提交结果 | 容器网络 |
| db | MySQL 持久化 | `127.0.0.1:17963` |
| redis | 唤醒计算 worker | 容器网络 |

`Docker Compose` 中 API 和 worker 使用同一本地 Python 3.11 镜像。数据库负责保存任务，Redis 用于唤醒，worker 同时轮询待办。演示模式启动时初始化一次，也可手工运行 `docker compose exec -T backend python -m scripts.seed_demo`。修改 JWT 密钥可在 `.env` 设置 `JWT_SECRET`。数据库演示配置和绑定均面向本机；`SEED_DEMO=false` 时不会自动创建演示账号或台账。此版本每栈运行一个 worker。

| 账号 | 权限 |
|---|---|
| `analyst@demo.local` | 导入、查看原始台账、提交分析、查看结果 |
| `admin@demo.local` | 分析员权限，以及批准或退回结果、查审计 |
| `viewer@demo.local` | 看台账摘要、获批结果及正式导出 |

三个演示账号的口令均为 `Demo-2611!`。

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:18463/api/health
```

可用下面的脚本验证三个登录，取原始 CSV 并重新导入。重复导入同名台账会返回 409。

```bash
#!/usr/bin/env bash
set -euo pipefail
base=http://127.0.0.1:18463/api
login() {
  curl -fsS "$base/auth/login" -H 'Content-Type: application/json'     --data "{\"email\":\"$1@demo.local\",\"password\":\"Demo-2611!\"}" |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])'
}
analyst=$(login analyst)
admin=$(login admin)
viewer=$(login viewer)
curl -fsS "$base/spec"
curl -fsS "$base/datasets/demo.csv" -H "Authorization: Bearer $analyst" -o /tmp/yangyang-abrasive-dress-demo.csv
python3 -c 'import json,sys; print(json.dumps({"name":"验收回导台账","csv":open(sys.argv[1],encoding="utf-8-sig").read()}))'   /tmp/yangyang-abrasive-dress-demo.csv | curl -fsS "$base/datasets" -H "Authorization: Bearer $analyst"   -H 'Content-Type: application/json' --data-binary @-
```

## 一班的验收流程

1. 08:20，分析员导入 `yangyang-abrasive-dress-demo.csv` 的演示副本，记录 `POST /api/datasets` 返回的 `id` 和校验值。
2. 08:25，核对 `GET /api/datasets/{id}?limit=3` 的读数和 `/api/spec` 的参数。
3. 08:30，调用 `POST /api/runs`，发送 `{"dataset_id": 2, "label": "交班试算", "settings": {}}`，替换为实际导入 ID。空设置使用项目默认参数。
4. 08:31，轮询 `GET /api/runs/{run_id}` 至 `completed` 或 `failed`，核对 `metrics`、`items`、`details`。
5. 08:40，负责人调用 `POST /api/runs/{run_id}/review`，发送 `{"decision":"approved","note":"已核对输入、计算和业务建议"}`。
6. 08:45，使用查阅账号下载 `GET /api/runs/{run_id}/export/items` 与 `/export/metrics`。写入请求和私有读取需要 `Authorization: Bearer <access_token>`。
7. 08:50，负责人在 `GET /api/audit` 核对导入、排队、执行、完成及复核状态。

状态和角色集中在 `backend/src/constants/workflow.py`，由 API schema、服务和数据表引用。项目模型在 `backend/src/domain`，依次包含数据契约、演示采样、行校验、拟合、评估和业务决策。项目首次在容器数据库运行时由 `backend/migrations/bootstrap.py` 建表。用 `docker compose down` 停止，演示验收完成后可用 `docker compose down -v --remove-orphans` 移除演示卷。

## 月度代价对比与关账

单次运行的 `POST /api/runs` 只看本份台账，同一修整批可能在一份评估里留出、在另一份里训练，从而高估月度对比。月度账把当月**已签**评估合到一起，用一套规则避免跨评估泄漏：

- 全月只选一次分组留出批，选中的留出批从**每一份**入账评估的训练集中剔除，绝不进入任何入账评估的训练集。
- 每个留出批只归给一份评估，其首件全月只计入一次。
- 加权与等权模型在同一次评估里用同样的训练行、同样的留出首件和同一代价口径（误放行代价 × 不合格放行候选数 + 未进入放行候选的合格件数），因此两者的月度成本可直接比较。
- 只纳入同时含合格与不合格记录的已签评估，尽量多纳入。

| 接口 | 作用 | 权限 |
|---|---|---|
| `POST /api/months/{month}/close` | 关账当月，生成加权对等权的代价账；同一 `request_key` 重试返回原账，不重复冲补 | 分析员及以上 |
| `GET /api/months` | 已关账月份列表与最近一次关账 | 任意登录 |
| `GET /api/months/{month}` | 该月全部关账版本与晚到更正，原月账始终可查 | 任意登录 |
| `POST /api/months/{month}/corrections` | 登记晚到的批号更正 | 负责人 |

关账请求体：`{"request_key": "...", "effective_at": "2026-11-20T00:00:00+00:00", "settings": {}}`。更正请求体：`{"run_id": 3, "piece_id": "FP-001-01", "dress_run_id": "DR-003", "effective_at": "..."}`。两者都按 `effective_at` 的生效先后生效，与请求到达顺序无关：晚到更正只影响生效时间不早于其后的关账；重开同一时刻的关账在状态未变时不记冲补。若晚到更正把首件并入已关账批次，原月账照旧保留，下次关账按重选的评估生成一条 `adjustment` 冲补，其 `changes` 为相对上一版的增量。
