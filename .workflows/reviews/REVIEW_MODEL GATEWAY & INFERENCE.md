# Trụ Cột 5 — Quản Lý Mô Hình & Cổng Phục Vụ

> **Đơn vị phụ trách**: AI Infrastructure Engineer & Model Serving Lead

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Đối chiếu cấu hình phục vụ với [quy trình dự phòng GPU](../../docs/runbooks/gpu_failure.md).

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **5.1** | `[ ]` | **P0** | Định tuyến chính xác các alias `reasoning-llm`, `fast-llm`, `coding-llm` và `text-embedding-bge`. Khởi tạo fallback chain từ vLLM (GPU) sang llama.cpp (CPU) khi GPU quá tải hoặc mất kết nối. | [configs/litellm_config.yaml](../../configs/litellm_config.yaml) | So sánh alias yêu cầu với model trả về |
| **5.2** | `[ ]` | **P0** | Khi cụm GPU vLLM gặp sự cố/timeout (3 lần trong 30s) hoặc LiteLLM server tự fallback ngầm sang `llama-chat-backup`/`llama-server`/model hạ cấp, `TokenMetricsCallbackHandler` phát hiện model trả về, tăng `agent_model_proxy_fallback_total`, kích hoạt alert `ModelCircuitBreakerTripped` và chuyển mạch an toàn. | [src/agentic/llm/gateway.py](../../src/agentic/llm/gateway.py)<br>[deploy/monitoring/alerts.yaml](../../deploy/monitoring/alerts.yaml) | Đo thời gian chuyển dự phòng và khôi phục |
| **5.3** | `[ ]` | **P1** | Kiểm soát và theo dõi token tiêu thụ theo từng lượt đàm thoại và phân bổ theo từng model alias, ngăn ngừa cạn kiệt tài nguyên hoặc quá tải chi phí. | [src/agentic/llm/gateway.py](../../src/agentic/llm/gateway.py) | Đối soát agent_tokens_total với lượt và model |
| **5.4** | `[ ]` | **P1** | Đồng bộ context window vLLM (`--max-model-len 32768`) và llama.cpp (`-c 8192`), bật `--jinja` trên `llamacpp-chat.sh` (bỏ `--embedding false`) và cờ `--embedding` hợp lệ trên `llamacpp-embed.sh`. | `deploy/serving/vllm.sh`<br>`deploy/serving/llamacpp-chat.sh`<br>`deploy/serving/llamacpp-embed.sh` | Thử ngay dưới và trên giới hạn ngữ cảnh |

## Sau triển khai

- [ ] **T+1 Giờ**: Kiểm tra tỷ lệ lỗi 5xx từ LiteLLM và upstream LLM backends $< 0.01\%$, P99 latency $< 5.0$ giây.
- [ ] **T+24 Giờ**: Đánh giá số lần Circuit Breaker kích hoạt và tỷ lệ chuyển hướng failover từ GPU vLLM sang CPU llama.cpp; đối soát context window limits không bị vượt ngưỡng.
- [ ] **T+7 Ngày**: Rà soát phân bổ lưu lượng theo model alias (`reasoning-llm`, `fast-llm`, `coding-llm`) và tối ưu hóa tham số batch size / max tokens dựa trên dữ liệu tải thực tế.
