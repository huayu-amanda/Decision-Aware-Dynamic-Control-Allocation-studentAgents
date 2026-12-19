## 多 KC 选题与 DADC 演示说明

### 功能范围

本项目在基础 Student4Agent 系统上提供 DADC 演示扩展：

- `pilot_demo.py`：普通演示入口。
- `pilot_demo_DADC.py`：DADC 演示入口，使用 `ActionDADC`。
- `task_selection.py`、`student_state_adapter.py` 和 `memory.py` 等模块由两个入口共同使用。

这些流程用于方法演示，不代表真实学生实验，也不能据此得出学习效果结论。

### 题目中的 KC 字段

一道题可以关联多个主要知识点：

```json
{
  "id": "example_01",
  "primary_kcs": ["conditionals", "functions"],
  "related_kcs": ["variables"],
  "difficulty": "basic",
  "difficulty_rank": 1,
  "foundational": true
}
```

当前处理方式：

- `primary_kcs` 用于多 KC 选题和掌握度更新。
- `related_kcs` 保留在题目和回放数据中，但当前不参与 mastery 更新。
- KC 名称会进行规范化和去重；重复或无效项会产生对应的 reason code。
- Python 题库加载器当前要求题目包含 `primary_kcs`。
- 原有 `Action` 接口仍使用第一个有效 primary KC 作为 `know_name`。这是兼容字段，不表示题目只涉及这一个 KC。

题目 KC 标注质量需要后续结合领域知识检查和完善。

### 多 KC 选题

选题先受控制分配策略返回的候选题集合约束，再执行 mastery 难度边界过滤和评分。

#### 难度边界

每个 primary KC 根据当前 mastery 状态获得允许的运行时难度范围。多 KC 题目使用各 KC 允许范围的交集。

例如：

| KC 状态 | 允许的运行时 rank |
|---|---|
| low | 1、2、3 |
| medium | 2、3、4 |
| 两者交集 | 2、3 |

配置位于 `task_selection.py` 的 `MASTERY_ALLOWED_RUNTIME_RANKS`。

如果没有候选题落在边界内，系统返回：

```text
NO_ITEM_WITHIN_MASTERY_BOUNDARY
```

此时不会为了继续演示而跨越 mastery 边界。只有一道候选题时，也会检查边界。

#### 评分聚合

- 每个 KC 分别计算与题目难度的 mastery 适配分。
- 多 KC 题目使用其中的最低适配分作为聚合结果。
- 当启用弱项练习偏好时，使用题目各 KC 中最高的弱项分。
- 当前弱项偏好读取 `simulation.knowledge`，并非运行中实时更新的 KC mastery。
- 如果同时设置挑战难度和弱项练习偏好，当前实现优先使用挑战难度偏好。

这是一套保守的启发式规则，不表示系统能够确定学生实际使用了哪个 KC。

#### 缺失与兼容

- 多 KC 题目缺少某个 KC 的 mastery 快照时，该 KC 按 `unknown` 处理。
- 单 KC 题目没有 `mastery_by_kc` 时，选题模块仍支持旧的题目级 mastery 字段。
- 选题模块对没有有效 KC 的候选题使用 unknown 边界；但题库加载器可能更早拒绝缺少 `primary_kcs` 的数据。
- 选题明细记录 KC 列表、各 KC 评分、允许难度和 reason codes。

### KC 图辅助推荐

`tools/relation_graph.py` 提供 KC 关系查询。图中的边只作为关联信号：

- 不直接解释为先修关系或因果关系。
- 不替代 Memory 中的 mastery。
- 只对通过 mastery 边界过滤后的候选题提供有限加分。

两个 demo 使用上一道已完成题目的 `primary_kcs` 作为图查询参考。第一步没有上一题，因此没有图加分。

默认最大加分由 `task_selection.py` 中的配置控制：

```python
GRAPH_MAX_BONUS = 0.03
```

候选题只要有一个 primary KC 与参考 KC 存在图边，就获得该固定加分；同名 KC 不按图边匹配。

图缺失、为空或查询失败时，本轮图加分回退为 0。选题回放中的 `graph_details` 记录图查询原因和匹配信息。将 `GRAPH_MAX_BONUS` 设为 `0.0` 可以关闭图加分。

**图可查询不等于图可靠。** 图的构建方式、候选边计数、过滤阈值和低频边风险仍需结合构图脚本和实际数据检查。不能仅凭图接入成功就认为图稳定或具有教学意义。

### 多 KC 掌握度更新

一次作答后：

1. 单 KC 题目继续调用原有单 KC 更新逻辑。
2. 多 KC 题目使用作答结果作为共享的弱证据，按有效证据量更新相关 KC。
3. 更新结果写入当前 `Memory` 的 KC mastery 快照。
4. 每道题记录一条 KC 证据事件，不会为多个 KC 重复写入多条完整 factual record。
5. 下一步选题从当前 `Memory` 读取更新后的 mastery。

默认多 KC 证据配置位于 `student_state_adapter.py`：

```python
DEFAULT_MULTI_KC_EVIDENCE = 0.25
MAX_MULTI_KC_EVIDENCE_BUDGET = 1.0
```

更新函数支持调用方传入显式 `evidence_weights`。如果没有提供权重，当前代码会给各 KC 相同的折扣证据；当总量超过预算时，再按比例缩减。

**待完善：**当前默认回退仍是对多个 KC 等额分配，与“不做平均分配”的目标尚未完全一致。题库目前缺少可信的 KC 权重或分步作答证据，不能仅根据 KC 列表顺序推断贡献大小。确定替代规则前，应将当前结果视为演示性的暂定方案。

对于证据不足的 KC，即使暂定分数看起来较高或较低，状态仍可能保持 `unknown`。不能把暂定分数直接解释成已掌握或不会。

### Memory 与保存

新增的 KC 状态与基础系统原有的 factual、short-term、long-term Memory 结构分开：

- `kc_mastery`：当前 KC mastery 快照。
- `kc_evidence_events`：每次题目作答的 KC 证据明细。
- `KnowledgeProficiency`：原有 DNeuralCDM proficiency 读取接口；启发式 KC 更新不会写回或替代模型预测。

当前 demo 会把最终 KC 快照和证据事件写入回放结果，但不会在下次运行时自动恢复。重新运行会重新创建 Memory，并从 proficiency 先验初始化。

`Memory` 提供显式的 `save_kc_state()` 和 `load_kc_state()` 接口。若后续接入跨运行恢复，需要为不同学生、模拟 Agent 和运行选择隔离路径，并处理并发写入与恢复策略。

### 回放与界面

新回放字段包括：

- `selected_primary_kcs`：所选题目的主要 KC。
- `mastery_by_kc_before_answer`：作答前各 KC 的 mastery 快照。
- `selection_score_details`：选题评分及图查询明细。
- `kc_update_details`：本次多 KC 更新与证据分配。
- `no_allocation`：未分配题目时的终止步骤和原因。
- `final_kc_mastery`：运行结束时的 KC mastery 快照。
- `kc_evidence_events`：运行中的 KC 证据事件。

`no_allocation` 不属于已作答题目，不计入 `num_steps` 和作答成功率。

### 演示结果的限制

- 普通版 `pilot_demo.py` 当前沿用固定 `score=1` 的演示行为，没有对学生提交代码运行测试用例。其成功率和 mastery 更新不应解释为真实答题结果。
- DADC 版的 outcome 根据 proficiency 和题目难度模拟生成，不是真实代码测评结果；当前概率估计仍使用第一个兼容 KC 的 proficiency。
- 两个 demo 的控制分配策略当前仍以第一道候选题的第一个有效 KC 作为策略焦点；多 KC 聚合发生在后续选题评分中。
- 原有 `Action` / `ActionDADC` 的 factual record 和部分提示词仍使用第一个兼容 KC。多 KC 证据另行记录，不代表原有 Agent 提示流程已经全面多 KC 化。
- 答对或答错只能提供有限证据，不能确定学生具体使用了哪个 KC，也不能断言所有关联 KC 都已掌握或都不会。
- KC 图反映的是数据中的关联，不一定代表先修关系或因果关系，其稳定性需要结合实际数据进一步验证。

### 冒烟测试

在项目根目录运行以下命令，可以使用 mock LLM 进行演示，并把结果写入独立目录，避免覆盖默认回放文件：

```bash
python Code/pilot_demo_DADC.py --llm-provider mock --max-steps 5 --result-dir Code/pilot_demo_DADC_test
```

```bash
python Code/pilot_demo.py --llm-provider mock --max-steps 5 --result-dir Code/pilot_demo_test
```

如果结果中出现 `NO_ITEM_WITHIN_MASTERY_BOUNDARY`，可能是边界内无题导致的正常终止，需要结合候选题和日志判断。

冒烟测试只能检查流程是否运行；多 KC 评分、证据更新、Memory 读取、图回退和单 KC 兼容仍需自动化测试。若题库中没有真正包含多个 `primary_kcs` 的题目，还需要构造专门的多 KC 测试数据。