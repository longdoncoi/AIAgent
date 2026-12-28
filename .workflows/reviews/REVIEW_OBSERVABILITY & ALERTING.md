# Trụ Cột 8 — Khả Năng Quan Sát, Giám Sát & Cảnh Báo

> **Đơn vị phụ trách**: SRE Monitoring Lead & Lead Backend Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Đối chiếu [SLO](../../docs/slos.md) và kiểm tra việc gửi cảnh báo đến đích thực tế.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **8.1** | `[ ]` | **P0** | Toàn bộ A2A Client calls và MCP tool executions phải đính kèm header chuẩn W3C `traceparent`. Trace ID liên kết chính xác giữa Jaeger và LangSmith. | [src/agentic/observability/tracing.py](../../src/agentic/observability/tracing.py)<br>[src/agentic/a2a/client.py](../../src/agentic/a2a/client.py) | Theo cùng trace ID qua các dịch vụ |
| **8.2** | `[ ]` | **P0** | Cung cấp endpoint `/metrics` thu thập đầy đủ: `agent_request_duration_seconds`, `agent_tokens_total`, `agent_hitl_approvals_total`, `cache_hits_total`. | [src/agentic/observability/metrics.py](../../src/agentic/observability/metrics.py) | So sánh biến thiên bộ đếm với đầu vào |
| **8.3** | `[ ]` | **P1** | Nhóm cảnh báo trọng yếu trong `deploy/monitoring/alerts.yaml` gồm `HighLLMLatencyP99`, `HighAPIErrorRate`, `GPUOOMAlert`, `ModelCircuitBreakerTripped`, `HighPendingApprovalsQueue`; bản canonical phải đồng nhất với `deploy/k8s/monitoring.yaml` và vượt kiểm tra cú pháp bằng `promtool`. | [deploy/monitoring/alerts.yaml](../../deploy/monitoring/alerts.yaml)<br>[deploy/k8s/monitoring.yaml](../../deploy/k8s/monitoring.yaml) | Chạy `promtool check rules deploy/monitoring/alerts.yaml` và thử kích hoạt, phục hồi |
| **8.4** | `[ ]` | **P1** | Khi bật `LANGCHAIN_TRACING_V2=true`, hệ thống tự động ghi nhận spans, tokens, và feedback loops trực tiếp lên LangSmith project. | [src/agentic/observability/langsmith_tracer.py](../../src/agentic/observability/langsmith_tracer.py) | Đối chiếu span đã che PII với yêu cầu gốc |

## Sau triển khai


- [ ] **T+15 Phút**: Xác nhận Grafana Dashboards hiển thị đầy đủ metrics từ Prometheus `/metrics`.
- [ ] **T+1 Giờ**: Kiểm tra tỷ lệ lỗi API tổng thể $< 0.05\%$, xác nhận không có cảnh báo Prometheus Alertmanager nào đang kích hoạt (Firing).
- [ ] **T+24 Giờ**: Phân tích biểu đồ phân vị độ trễ P50/P90/P99 và kiểm tra liên kết phân tán W3C `traceparent` qua Jaeger và LangSmith.
- [ ] **T+7 Ngày**: Rà soát các quy tắc cảnh báo để tinh chỉnh ngưỡng trigger, tránh hiện tượng Alert Fatigue cho đội ngũ On-call.
