# 国产芯片支持总览

> 本文档统计 [Megatron-LM-FL](.) 与 [TransformerEngine-FL](../TransformerEngine-FL) 两个仓库对国产 AI 芯片的插件支持情况。

## 支持数量汇总

| 仓库 | 支持芯片数 |
|------|-----------|
| Megatron-LM-FL | 7 |
| TransformerEngine-FL | 9 |

## 芯片支持明细

| 厂商 | 芯片/加速卡系列 | Backend 名称 | Megatron-LM-FL | TransformerEngine-FL | 备注 |
|------|---------------|-------------|:--------------:|:--------------------:|------|
| 华为 | 昇腾 NPU | `npu` | ✅ | ✅ | Megatron 含独立 `plugin/Ascend/`；TE-FL `vendor/npu/` |
| 摩尔线程 | MUSA GPU | `musa` | ✅ | ✅ | 两仓均有完整 platform/backend 实现 |
| 昆仑芯（百度） | 昆仑 XPU | `kunlunxin` | ✅ | ✅ | Megatron 含独立 `plugin/kunlunxin/`；TE-FL `vendor/kunlunxin/` |
| 燧原科技 | Enflame GCU | `enflame` | ✅ | ✅ | 两仓均有 platform/backend 实现 |
| 沐曦集成电路 | MetaX GPU | `metax` | ✅ | ✅ | Megatron `plugin/metax/`（未入 platform_register）；TE-FL `vendor/metax/` |
| 璧仞科技 | Biren SUPA | `supa` / `biren` | ✅ | ✅ | Megatron 注册为 `supa`；TE-FL 注册为 `biren` |
| 平头哥（阿里） | 玄铁 TXDA | `txda` | ✅ | ❌ | 仅 Megatron-LM-FL 支持 |
| 海光信息 | 深算系列 DCU | `hygon` | ❌ | ✅ | 仅 TE-FL 支持，含 FlashAttention 适配 |
| 天数智芯 | BI 系列 GPU | `iluvatar` | ❌ | ✅ | 仅 TE-FL 支持 |
| 清微智能 | 清微芯片 | `tsingmicro` | ❌ | ⚠️ | TE-FL 仅有 `patches.py`，支持尚不完整 |

图例：✅ 已支持　❌ 未支持　⚠️ 部分支持

## 各仓库说明

### Megatron-LM-FL

插件入口：`megatron/plugin/`

- **Platform 层**（`megatron/plugin/platform/`）：统一的 `PlatformBase` 抽象，各芯片实现 `is_available()`、分布式后端映射等接口，通过 `platform_register.py` 注册。已注册平台：MUSA、TXDA、NPU、Enflame、KunLunXin、SUPA。
- **芯片专属 Override**：Ascend（`plugin/Ascend/`）和 KunLunXin（`plugin/kunlunxin/`）有独立目录，含 distributed、tensor_parallel、transformer 等细粒度 override。
- **MetaX**：`plugin/metax/` 目录存在但尚未在 `platform_register.py` 中注册，属于在建支持。

### TransformerEngine-FL

插件入口：`transformer_engine/plugin/`

- **架构**：采用 OpRegistry / Policy / OpManager 三层设计，`core/backends/vendor/` 下每个芯片一个目录，注册各算子的后端实现（如 FlashAttention、LayerNorm、GEMM 等）。
- **FlagOS 集成**：`core/backends/flagos.py` 提供跨芯片统一调度层。
- **清微（Tsingmicro）**：目前仅有 `patches.py`，算子注册尚不完整。

## 参考

- Megatron-LM-FL platform 注册：[`megatron/plugin/platform/platform_register.py`](megatron/plugin/platform/platform_register.py)
- TransformerEngine-FL vendor backends：[`transformer_engine/plugin/core/backends/vendor/`](../TransformerEngine-FL/transformer_engine/plugin/core/backends/vendor/)
