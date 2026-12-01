# 独立启动SGLang HTTP服务，和TorchSpec内部创建离线Engine的训练入口不同。
# TP8与多模态/工具解析服务参数用于在线请求；这里没有启动训练器或Mooncake特征供料。
export SGLANG_DISABLE_CUDNN_CHECK=1

python3 -m sglang.launch_server \
  --model-path moonshotai/Kimi-K2.5 \
  --port 12346 \
  --enable-metrics \
  --served-model-name moonshotai/Kimi-K2.5 \
  --tensor-parallel-size 8 \
  --host 0.0.0.0 \
  --context-length 262144 \
  --enable-multimodal \
  --tool-call-parser kimi_k2 \
  --reasoning-parser kimi_k2 \
  --trust-remote-code \
  --mem-fraction-static 0.85 \
  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 32}' \
  --disable-flashinfer-autotune
