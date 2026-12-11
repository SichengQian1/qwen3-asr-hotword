# H200 多说话人听辨台（第一版）

音频来自已解压的 REAL‑T EVAL2 中文 external 包。每条记录绑定一段多人混音和一个预先指定的机主原文。网页不作说话人分离，不给不同人的话强行贴标签，不把参考文本、机主 ID 或注册音频交给模型。只在选定样本时做整段在线推理；播放不是逐块流式解码。旧批测的 94.87% 是 291 条逐条目标 CER 的平均，本页面不报告新的全集分数。

**窗口一：模型服务。** 进入分配到 H200 的容器及已有 qwen3-asr-hotword 环境。以下以物理 5 卡为例，自行替换。与原 baseline.py 同用本地 Transformers，自动选择 BF16/FP16、固定中文、最多 512 个新 token；交互时一次一条。UI 不占第二张 GPU。

```bash
cd /host_home/star/q00933266/qwen3-asr-hotword
git pull --ff-only origin codex/g2p-coverage-scan
python -u -B scripts/multispeaker_demo.py model --gpu 5
```

**窗口二：UI。** 在同一容器打开另一个终端。确认窗口一已打印就绪。

```bash
cd /host_home/star/q00933266/qwen3-asr-hotword
curl -fsS http://127.0.0.1:8011/health
python -u -B scripts/multispeaker_demo.py ui --data /host_home/star/q00933266/multi_speaker/realt_zh291
```

默认即使用仓库同级 multi_speaker/realt_zh291。清单为 manifest.jsonl，启动时校验每条 WAV 的 SHA256。看到“291 条样本”后，点选录音和模型，再点播放；屏幕同时显示机主原文及实际输出。暂停和继续播放不会重复推理；“重新识别”会重新调用 API。服务断开时可先听音频，恢复后点重试。不同浏览器独立选择样本，GPU 服务串行推理。

**访问：** 工区内网直接打开 https://10.44.168.92:8445/，无需登录、口令或逐人创建 SSH 隧道。端口单独使用，不影响旧平台 8444。首次自签证书按工区浏览器策略信任；也可用已有的 --tls-cert、--tls-key。若容器使用 Docker bridge 且未映射 8445，在**宿主机**的 /home/star/q00933266/qwen3-asr-hotword 中运行窗口二打印的转发命令（容器自定义 hostname 时改为 docker ps 显示的容器 ID），保持转发终端运行。也可直接发布同名容器端口；网络须允许访问该端口。没有公网部署步骤。

**新增模型：** 在 configs/multispeaker_models.json 添加不同 id、显示 label 及服务端可访问的 url，重启 UI 即出现在下拉框。约定为 POST 到配置的 URL，Content-Type: audio/wav，请求体为单条 WAV 的原始字节；成功返回 JSON：`{"text":"识别内容"}`。其它协议需要适配。浏览器不能指定任意 URL，只能选择已登记的模型服务。

**复核与停启：** GET /api/catalog 返回样本及模型清单；只读数据包，不改写 results/predictions.jsonl；仅 HTTPS 证书写到 outputs/multispeaker_demo/。Ctrl+C 可停止各进程，无需 resume。遇错返回窗口一/二的错误和样本编号即可，无需上传模型或录音。
