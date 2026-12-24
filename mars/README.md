# mars/ 目录说明

本目录存放 torchvision-mars 移植项目的全部 Mars 侧新增文件（上游源码树保持原样，
零源码改动）。维护技能：`mars-hpcc-github`（总规范）+ `mars-hpcc-offline-build`
（离线真卡编译底座）+ `mars-hpcc-torchvision`（项目专属）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.orig.md` | 上游 torchvision README 原样备份（发布前禁串核验对象之一） |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 只留代码块） |
| `ENV.md` | 真机环境快照（SDK/驱动/toolchain/环境变量/wheelhouse 口径） |
| `PERF.md` | 性能基准与优化台账（解码/编解码吞吐绝对值 + 测试条件） |
| `PROMPT.md` | 完整移植提示词（结构化文档，非技能） |
| `requirements.txt` | 本项目新增依赖（精确版本，单一事实源；上游清单保留原位） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 测试覆盖率摘要（四态清单：ops / api） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `samples/` | Demo 案例（一案例一文件夹） |
| `tests/` | 功能测试代码（`run_all.sh` 一键运行，可复现） |
| `scripts/` | 依赖安装等脚本（离线感知） |

## 与根目录 README / AGENTS.md 的分工

- 根 `README.md` / `README_CN.md`：面向用户的十节门面（能力、入口命令、覆盖率结论）。
- 根 `AGENTS.md`：约束、条件、过程描述、验证数据、审计记录（仓内唯一 mars 版本标识载体）。
- 本目录：可复现的测试/基准/脚本 + 逐项明细文档。

## 测试覆盖（详见 `reports/`）

涉及类别：算子（_C 视觉算子 / image 编解码 / video_reader 视频解码）+ 函数 API
（ops/transforms/io/models/datasets/utils 模块族）。一键复现：

```bash
bash mars/tests/run_all.sh
```