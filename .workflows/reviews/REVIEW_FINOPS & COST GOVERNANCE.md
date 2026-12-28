# Trụ Cột 13 — Quản Trị Chi Phí & Tối Ưu Hóa Tài Nguyên Đám Mây

> **Đơn vị phụ trách**: FinOps Lead & Cloud Cost Architect & AI Infrastructure Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Kiểm tra hạn mức theo tenant trên runtime. Dùng agent_cost_billing_total để đối soát danh tính. Metric tổng hợp không đủ để tính phí.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **13.1** | **CONFIGURED — runtime verification pending** | **P0** | LiteLLM cấu hình `max_budget` và `budget_duration` cho từng API Key của tenant. Khi chạm ngưỡng 100% hạn mức, request bị từ chối với mã lỗi `429 Too Many Requests`. | [configs/litellm_config.yaml](../../configs/litellm_config.yaml) | So sánh hai tenant ở sát và vượt hạn mức |
| **13.2** | **IMPLEMENTED — runtime verification pending** | **P0** | Redis checkpoint có TTL mặc định 7 ngày và tenant-scoped cleanup; PostgreSQL có `created_at` do migration quản lý và CronJob hằng ngày xóa toàn bộ bảng checkpoint của thread không hoạt động quá 30 ngày. Backend unavailable thì fail closed. | [src/agentic/memory/redis_saver.py](../../src/agentic/memory/redis_saver.py)<br>[src/agentic/memory/data_lifecycle.py](../../src/agentic/memory/data_lifecycle.py)<br>[deploy/k8s/checkpoint-retention.yaml](../../deploy/k8s/checkpoint-retention.yaml) | Đếm checkpoint hết hạn trước và sau dọn |
| **13.3** | **CONFIGURED — runtime verification pending** | **P1** | KEDA `ScaledObject` giữ 4 replicas vLLM từ 06:00 đến 23:00 và giảm về minimum 1 replica từ 23:00 đến 06:00 theo `Asia/Ho_Chi_Minh`; lỗi trigger fallback về 1 replica. | [deploy/overlays/production/vllm-scheduled-scaling.yaml](../../deploy/overlays/production/vllm-scheduled-scaling.yaml) | Đối chiếu GPU và chi phí theo khung giờ |
| **13.4** | **IMPLEMENTED — runtime verification pending** | **P1** | Mọi request qua API Supervisor và LiteLLM Gateway đều đính kèm metadata đã xác thực: `client_id`, `department`, `environment`, `agent`; đồng thời phát metric phân bổ chi phí. Không fallback sang `user_id` để tránh cardinality theo người dùng. | [src/agentic/core/execution_context.py](../../src/agentic/core/execution_context.py)<br>[src/agentic/llm/gateway.py](../../src/agentic/llm/gateway.py) | Đối soát sổ phí với số token và danh tính đã xác minh |
| **13.5** | **CONFIGURED — runtime verification pending** | **P2** | Alertmanager cấu hình rule `TokenSpikeAnomalyAlert`: Khi tổng số token tiêu thụ trong 15 phút tăng gấp đôi so với cùng kỳ tuần trước, kích hoạt thông báo kênh Slack FinOps. | [deploy/monitoring/alerts.yaml](../../deploy/monitoring/alerts.yaml) | Đo ngưỡng kích hoạt và thời gian nhận cảnh báo |

## Sau triển khai

- [ ] **T+24 Giờ**: Đối soát tổng lượng token thực tế tiêu thụ so với hạn mức Token Budget đã cấp phát theo tenant.
- [ ] **T+24 Giờ**: Kiểm tra cơ chế tự động scale-down GPU ngoài giờ làm việc đã kích hoạt chính xác để tiết kiệm chi phí.
- [ ] **T+7 Ngày**: Đối soát tổng chi phí hạ tầng thực tế (GPU instance, CPU cluster, Vector DB, Bandwidth) so với mô hình dự toán tài chính FinOps.
