# 910B 中英热词本地增删与句间热更新

适用原 zh_en_ascend2696.zip（183 类、epoch 25）。一次安装升级 ZIP；以后不再回 H200 制表、不重训、不改基座。当前是本地逐句 WAV 检索入口，不会自动更新另一个生产服务；原 run_ascend.py 仍是固定表离线对照入口。

### 1. 一次性安装

在**已解压的原包 zh_en_ascend 目录**、原独立推理环境运行。不要覆盖原 assets/ 或 manifest.json。

```bash
sha256sum /实际路径/ascend_hotupdate_v1.zip   # 对交付方提供的 SHA256
unzip /实际路径/ascend_hotupdate_v1.zip      # 解出 live/ 子目录
python run_ascend.py --check --model /models/Qwen3-ASR-1.7B
python live/hotwords.py status
```

编辑器在 CPU 上运行。升级包附固定普通话 3.0.0、美式／英式 3.3.0 MFA G2P 模型、符号表和训练时的前端代码，不附跨架构二进制环境。给词库维护者一次性准备**独立 CPU 环境**（不要改 torch_npu 环境）：

```bash
conda create -y -n rag-mfa -c conda-forge --override-channels python=3.12 montreal-forced-aligner=3.4.3 pypinyin=0.55.0 jieba=0.42.1
conda run -n rag-mfa python -c 'from montreal_forced_aligner.g2p.generator import PhonetisaurusRewriter; import jieba,pypinyin,pynini'
```

已有配套 3.4.0 或 3.4.3 环境也可用。若 NPU 主机 aarch64 无配套 Conda 二进制，或禁外网，可在**同事本侧**的 Linux CPU 机器使用同一升级包及原包，由两端共享同一个可写的 hotword_state 目录（支持 flock 与原子 rename；模型文件也可各自部署），或由管理员提供目标架构离线环境。写入端和读取端必须实际使用同一份状态目录。

### 2. 启动常驻检索（终端 A）

在原推理环境、单颗已分配的测试芯片执行，仅启动一次：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -u live/run_live.py --backend npu --model /models/Qwen3-ASR-1.7B --out ./live_results
```

出现 READY 后，直接输入一行 JSON，按回车，等待回执，再输入下一句。相对 WAV 路径从启动目录解析，sample_id 用新的文件名。Ctrl-D 退出。首次和重启均在**每句开始前**读取当前版本。每条音频的所有 2 秒前缀及句尾固定同一版词表，整句完成后输出标准 delivery ZIP 及版本回执。CUDA 测试可将 --backend 改为 cuda。

### 3. 同事自己加词、查词、删词（终端 B）

两个终端均在同一个 zh_en_ascend 目录操作。运行示例：

```bash
conda run -n rag-mfa python live/hotwords.py add 星澜阅读灯 --lang zh
conda run -n rag-mfa python live/hotwords.py add "Maple Beacon" --lang en
conda run -n rag-mfa python live/hotwords.py add "Maple Beacon" --lang en --accent uk
conda run -n rag-mfa python live/hotwords.py add "客厅TV" --lang zh --spoken "客厅 tee vee"
python live/hotwords.py show 星澜阅读灯
python live/hotwords.py remove 星澜阅读灯 --lang zh
python live/hotwords.py remove "Maple Beacon" --lang en
python live/hotwords.py status
```

英语默认 us，--accent uk 可补另一读音；--lang zh 中的英文部分走 us。数字、缩写、非标准拼读用 --spoken 指定真实口头说法；不改变展示词。MFA 不支持的输入、未知音素或错误发音生成会报错且不发布。相同规范词面和读音不重复加入；新读音属于同一词面，检索只占一个候选名额。删除移除该语种所有读音；跨语种共有的读音保留另一语种。语种用于维护发音，不改变中英联合检索策略。同音不同词面分开。不可删空整张表。

编辑器串行写入完整新版本并原子切换 CURRENT；旧表保留，原始包的基座、Head 和 183 类映射仍校验。推理在下一句边界校验表并重建 CPU 索引，复用同一音频塔和 Head；无更新时不重建。若新表损坏，日志提示并用上个可用索引，实际使用版本以每句回执为准。

### 4. 验证下一句生效：同一进程、同一 WAV，先无、后有、再无

选一个原表没有的词，例如先用 show 确认“星澜阅读灯” matches 为空。录一条清晰说“请打开星澜阅读灯”的录音 demo.wav。保持终端 A 不退出：

1. A 输入 `{"sample_id":"before","language":"zh","audio_path":"demo.wav"}`，等回执。
2. B 执行上面的中文 add。A 输入 `{"sample_id":"added","language":"zh","audio_path":"demo.wav"}`，等回执。
3. B 执行中文 remove。A 输入 `{"sample_id":"removed","language":"zh","audio_path":"demo.wav"}`，等回执。
4. B 运行：

```bash
python live/verify_live.py 星澜阅读灯 live_results/before.zip live_results/added.zip live_results/removed.zip
```

工具分别判断：①同一进程与会话、同一 WAV，词数和词表哈希在下句话切换；②目标是否在实际门控 Top7 中从“无→有→无”，并列出 Top5/7 的命中步骤。版本已切换但新增后没命中，只代表该音频未过检索门控，不能宣称召回成功；检查读法、录音和分数。每次验证选新的输出目录或新的 sample_id，不覆盖旧结果。
