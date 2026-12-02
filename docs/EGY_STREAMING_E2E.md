# 埃及阿语：动态 Prompt 流式端到端模拟

## 工区运行

分支：`codex/g2p-coverage-scan`。在原 `qwen3-asr-hotword` 环境执行：

```bash
cd /host_home/star/q00933266/qwen3-asr-hotword
git pull --ff-only origin codex/g2p-coverage-scan
python -u -B scripts/run_egy_streaming_e2e.py --gpu 4
```

默认物理 GPU 4，子进程内为 cuda:0。先自动进行20条工程联调（覆盖三个来源及正负例），
三组都完成后自动跑全量，不再需要手动确认。20条仅检查执行链路，不用于选择门限或报告
总体质量；全量包含这20条，复用已经完成的结果。`--check` 只检查输入与环境。

入口配置：`configs/egy_streaming_e2e.workzone.json`。默认输出：
`outputs/egy_ep29_streaming_e2e_mem15/`，不会覆盖整段检索或训练结果。

首次运行在Decoder启动前因空闲30.27 GiB小于50%预算69.91 GiB而退出，
之后曾用15%固定预算恢复。用户确认目前慢在三组ASR，现已改为**动态预算＋三组并批**。
目录继续沿用`mem15`历史名称，实际预算以`Decoder memory`日志为准。

若任务仍在执行，先在原终端按一次Ctrl+C并等待退出，再拉取代码执行上方命令。
本次不改配置文件或原contract；允许已审阅旧runner SHA `9c274bf1…543f5f3`
及并批版 `c8504269…646fc` 升级。既有`memory_runtime_upgrade.json`保留，
新增`token_limit_runtime_upgrade.json`记录输出上限重试升级。已完成的前缀和ASR组合保留，
未完成组合重做。其他模型、数据、词表或算法代码变化仍拒绝混用。

## 固定输入

- 新 EGY ×3，第29轮 Head：`outputs/en_egy_480_up3_standalone_v1/head/ctc_head_best.pt`。
- r15 `checkpoint-5100-merged` 同时用于特征提取和 ASR 解码；由已冻结 Encoder plan 获取路径。
- 原整段评测 `outputs/egy_ep29_corpus_hotwords_v1/selected_audio.json` 的2078条原始音频，
  按时长 open-source/gaoshan/coarse 8:1:1；不另抽样、不加噪。
- 原 `table.json` 共383条、379条可检索。词表 SHA：
  `088052f81ae19f23373f0745225f717cae36f75e9925b9099b891207a8d217a0`。
- 580个目标词—音频对，包含发音不可用条目的目标，不缩小分母。
- 词表已经根据本批语料构造，因此这是语料条件化词表评测，不是未知业务词表盲测。

源 test 清单重新验哈希并重建确定性选样；再次检查训练/验证的音频和可识别录音隔离。
运行前后检查 Head、模型权重、词表、配置和相关代码身份。

## 三组对照和实际执行

1. `no_rag`：官方流式状态机，不注入热词。
2. `top5`：当前累计音频产生的 Operating Top5 候选，刷新当前步 prompt。
3. `top7`：同一份候选中的 Operating Top7，其他设置相同。

每2秒送入新音频；不足2秒的尾段也处理。CTC 在每个边界只读取截至该时刻的累计音频。
使用既有 Anchor64、score≥0.75、edit_ratio≤0.35、posterior≥0.5；不足5/7条不硬凑。
不把整段检索结果直接用于第一个时间点，也不把原文、正确目标提供给 Decoder。

前缀检索进程先运行并退出，再启动 Decoder，因此不会同时在同一GPU加载两套大模型。
Top5/Top7共享前缀结果；回放严格要求当前音频长度等于缓存边界，不能提前使用后续候选。
这复现了因果输入和动态 prompt 的语义，但不是并发线上服务或实时延迟测量。

官方 `qwen-asr==0.0.6` 管理分块、历史输出及回退窗口（2个chunk、5个token）。
每步通过官方 initializer 生成新的 prompt 元数据，仅刷新 `prompt_raw/context/force_language`，
保留音频和转写状态；最终生成请求的 prompt、token摘要、音频长度也会记录和核验。

复用原有 `.venv/qwen_asr_vllm023_cu129/bin/python` 中 native vLLM 0.23.0。
官方状态机留在主环境，vLLM位于独立子进程，避免旧 qwen-asr 注册覆盖新版原生实现。
不安装/升级任何包，不下载模型。缺环境时在全量GPU工作开始前报告明确路径。
Decoder 使用 r15、FP16、temperature=0、seed=20261123、max_new_tokens=512、
max_model_len=8192、eager、关闭prefix cache；模型、采样、Prompt及评分规则保持一致。
同一音频最多三个独立官方状态并行推进。请求队列最多等待20ms收集最多三个请求，
一次调用同一vLLM引擎的generate批量解码（max_num_seqs=3）；不加载三份模型。
每个状态拥有独立prompt、音频累计和历史输出，结果按请求顺序及prompt摘要/长度核验。
只有一组或两组未完成时也正常运行，无须等第三组，不会重跑已完成组合。

默认`--decoder-memory auto`：每次Decoder启动时读取逻辑cuda:0的实际空闲/总显存，
预算为 `free - max(2 GiB, 10% × free)`，向下换算为vLLM占整卡比例。
上次30.27 GiB空闲时约申请27.24 GiB；这不是运行中持续扩容，其他任务仍可能改变空闲量。
显存、有效比例、物理卡和并发数记录在`decoder_launches/*.json`，汇入最终报告。
`--decoder-memory fixed`可显式恢复配置中的15%分配；并批仍保留。

启动日志`Streaming resume: completed=...; pending=...`显示实际待处理组合；
`Native decoder batch=... requests=3 elapsed=...`证明请求已并批，并记录该批耗时。
各请求的`batch_id/batch_size/batch_seconds`保存在实际请求证据里，不能把三个重复批次耗时
相加当作墙钟耗时。加速幅度需要H200实测，不能宣称一定三倍。
并批可能产生浮点差异，不保证逐字节复现单序列结果；复用的旧结果与新增批次通过
`legacy_cells_without_launch_id`及每条`decoder_launch_id`区分，模型与评测口径不变。
每步初始输出上限仍为512。仅遇到`finish_reason=length`的请求按1024、2048上限重试，
并受8192减实际输入token数的上下文余量限制；同一前缀、同一prompt重新生成，
不把截断文本接入后续流式状态。正常同批请求保留，不重复生成。
仍触顶的音频×模式组合记入`failures/<mode>/`，其他组合继续执行；
`token_limit_events/`保存样本ID、模式、音频前缀长度、各次上限及截断输出供定位。
这能区分后续重试是否恢复，不能仅凭触顶判断原音频太长还是模型重复输出。

## 输出与指标

- `report.json`：全量三组和分来源指标。
- 若有重试后仍触顶的组合，`status=needs_review`，`unresolved_combinations`列出具体问题；
  全量`by_mode/by_source`为空，仅另列三组均完成样本的`paired_completed_subset_only`，
  明确保留`expected_target_pairs_full_set=580`，不冒充全量召回。
- `smoke_report.json`：20条执行链路检查结果，不能当总体指标。
- `asr/{no_rag,top5,top7}/*.json`：逐音频结果。`payload` 中含原文、最终转写、
  每步 `timeline`（累计时刻、候选、prompt、部分转写）及实际 Decoder 请求。
- `prefixes/*.json`：因果音频前缀、检索结果和计算时间，不含特征张量。
- `contract.json`、`runtime_main.json`、`runtime_decoder.json`：数据/模型/代码/环境身份。
- `return_summary.zip`：小报告、身份及本次升级审阅记录；无需传音频、模型或全部时间线。

主结果是最终文本的热词召回率（正确目标词—音频对 / 580），不是候选集合召回率。
同时报告 corpus WER/CER、正确注入目标在最终文本中的出现比例、错误候选落入文本的比例、
负样本出现原文未记载词表词的比例，以及相对于无RAG的逐目标新增/丢失数量。
正确注入与最终出现的共现不能直接证明因果采纳；配对新增/丢失有助于判断实际增益。
原文未记载并不等价于人工听音确认未说，尤其阿文拼写存在差异，须保留这一口径。

WER/CER采用既有 Arabic normalization：NFC、大小写归一、去短元音/叠音符/延长符、
标点转空格；保留不同alef、ya、ta等字母区别。汇总编辑距离除以汇总参考长度，
不是逐句WER的平均。热词匹配与原整段评测保持同一口径：最长不重叠目标，重复提及只算一次。
1647条负样本也参与WER/CER与误报统计，不只评估431条正样本。

## 续跑与核验

中断后重复原命令；完整且身份匹配的逐音频前缀/逐模式ASR结果复用，未完成单元重做。
缓存有内容校验，不接受损坏或不同输入的旧结果。改变配置、词表、模型或相关代码时
指定新的 `--output-dir`；本次已审阅的资源/调度及触顶重试升级例外，可保持原目录续跑。
之前正常停止的输出无需因上限增加重做；失败组合没有成功缓存，下次仍会重试。
一个输出目录只能由一个任务占用；不删除已有成果。

```bash
jq '{status,samples,completed_combinations,expected_combinations,unresolved_combinations,by_mode}' outputs/egy_ep29_streaming_e2e_mem15/report.json
```

应看到 `status=completed`、2078条，三组 `target_pairs` 均为580。
回传 `outputs/egy_ep29_streaming_e2e_mem15/return_summary.zip` 即可。
本地无H200和工区模型，只能验证执行逻辑；实际端到端指标由工区运行产生。

## 下游流式 Top5／Top7 delivery（2026-12-02）

只交付RAG候选时，不必重跑三组Decoder转写。已有上述流式运行的
`contract.json`和冻结语料后，在容器内执行：

```bash
cd /host_home/star/q00933266/qwen3-asr-hotword
conda activate qwen3-asr-hotword
git pull --ff-only origin codex/g2p-coverage-scan &&
python -u -B scripts/export_egy_stream_delivery.py --gpu 4
```

`--gpu`可改物理卡号。默认源目录为`outputs/egy_ep29_streaming_e2e_mem15`。
脚本核对原合同、epoch29 ×3 Head、r15权重、词表、音频与已保存前缀身份；
复用已完成的检索，缺少的音频补跑全部因果前缀。全部缓存已存在时不加载模型、不占GPU。
不调用Decoder、不重新提词、不重新标注，不依赖ASR的`report.json`是否completed。
使用源运行的同一独占锁；不要与原流式评测同时启动。
若使用另一个原运行目录，加`--source-run /绝对路径/运行目录`。
该目录必须已有本轮流式合同；此入口不初始化全新的端到端实验。

输出：

```text
outputs/egy_ep29_streaming_e2e_mem15/delivery.zip
outputs/egy_ep29_streaming_e2e_mem15/delivery/stream_contexts.json
outputs/egy_ep29_streaming_e2e_mem15/delivery/audio_manifest.json
outputs/egy_ep29_streaming_e2e_mem15/delivery/durations.json
outputs/egy_ep29_streaming_e2e_mem15/delivery_report.json
```

**给下游`delivery.zip`，回传小文件`delivery_report.json`。** ZIP仅包含上述三个delivery JSON，
不包含模型、音频、参考文本、目标词答案或Decoder转写。音频清单指向原工区绝对路径，
接收方需要能读取相同挂载或自行做路径映射。

契约沿用现有流式接口：

- `stream_contexts.json`顶层为`RAG_top5_stream`和`RAG_top7_stream`。
- 下层key分别为`egy_open_source@@ar`、`egy_gaoshan_train@@ar`、`egy_coarse_train@@ar`；
  utterance ID保留原`selected_audio.json`中的完整`id`，不是WAV basename。
- 每条音频依次对应2秒、4秒……以及句尾；每步为`{word, phoneme, score}`列表。
  空候选保留`[]`，不沿用前一步结果。Top5为同一步门控Top7的前5项，不额外重排。
- `same-step`：当前前缀的候选用于当前步，不能提前用于之前的音频。
  当前缓存由累计前缀推理得到，包含句尾，不是整段候选复制到每步。
- `phoneme`为冻结热词表中同一条目的IPA单位串；候选ID与词面必须匹配有效词条。
- `durations.json`为`{key: {utterance_id: 秒数}}`；数组长度为`ceil(duration/2)`。
  不提供热词实际发生时间戳。

小报告分别统计`last_context`（句尾列表）和`ever_delivered`（所有步曾交付的词去重），
包括Top5／Top7目标召回、分来源结果。保留2078条、580个目标句词对与未激活目标，
不因发音失败或无候选缩小分母。它是纯检索指标，不是最终ASR关键词召回率。
样本仍为原始音频、按时长8:1:1冻结选择，不改变原来的语料条件化提词口径。

中断后重复同一命令；保留完成的前缀，交付文件只允许同内容重复发布，拒绝覆盖不同内容。
原ASR`report.json`不改写。明确只导出、不补GPU推理时加`--export-only`，缺前缀将报错。

完成后可核验：

```bash
R=outputs/egy_ep29_streaming_e2e_mem15
unzip -t "$R/delivery.zip"
jq '{status,sample_count,prefix_count,best_epoch,all,schema_validation,delivery_zip}' "$R/delivery_report.json"
```
