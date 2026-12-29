# Runbook: Notification & Alert Webhooks (Slack, Telegram, Zalo)

Tài liệu vận hành cho hệ thống gửi notify/alert từ AIAgent qua Alertmanager bridge và Redis Streams (`redis_state_url`).

## 1. Kiến trúc & ranh giới bảo mật

- **Nguồn sự kiện:**
  - Hạ tầng/SLO: Prometheus → Alertmanager (`alertmanager-svc:9093`) → `POST http://agentic-api-svc:8000/api/v1/webhooks/alertmanager` (internal-only, không đưa ra Ingress công cộng).
  - Runtime: `hitl_pending`, `hitl_decision`, `manual_review_required`, `task_failed`, `retention_failed` đi qua `emit_registered_notification`.
- **Least privilege:** Chỉ `agentic-api-secrets` giữ token/URL webhook; `chat-worker` và sub-agents chỉ enqueue vào `redis_state_url` (`noeviction`).
- **Tự bảo vệ:** Tất cả payload đều chạy qua `redact_pii()` + `redact_credentials()`, URL token bị mask trong log/DLQ, Telegram tắt link preview (`disable_web_page_preview=true`), Slack escape `mrkdwn`.

## 2. Thiết lập credential trong Vault (`secret/agentic/production`)

| Kênh | Vault property | Env trong ConfigMap |
| --- | --- | --- |
| Alertmanager bridge | `alertmanager_webhook_token` (≥32 ký tự ngẫu nhiên) | `ALERTMANAGER_WEBHOOK_ENABLED=true` |
| Slack | `slack_webhook_url` (`https://hooks.slack.com/services/...`) | `SLACK_NOTIFICATIONS_ENABLED=true`, `SLACK_MIN_SEVERITY=info` |
| Telegram | `telegram_bot_token` | `TELEGRAM_NOTIFICATIONS_ENABLED=true`, `TELEGRAM_CHAT_ID`, `TELEGRAM_MESSAGE_THREAD_ID` (tùy chọn) |
| Zalo Bot API | `zalo_bot_token` | `ZALO_NOTIFICATIONS_ENABLED=true`, `ZALO_MODE=bot`, `ZALO_CHAT_ID` |
| Zalo OA v3 | `zalo_oa_access_token`, `zalo_oa_refresh_token`, `zalo_oa_app_secret` | `ZALO_MODE=oa_v3`, `ZALO_OA_APP_ID`, `ZALO_OA_RECIPIENT_ID` |

## 3. Kiểm thử & chẩn đoán

- Kiểm tra trạng thái kênh (đã ẩn secret): `GET /api/v1/admin/notifications/status` (yêu cầu `platform_admin`).
- Gửi tin test bỏ qua dedup: `POST /api/v1/admin/notifications/test` với body `{"channel":"slack"}` (hoặc `telegram`, `zalo`).
- Xem DLQ: `GET /api/v1/admin/notifications/dlq?limit=50`.
- Replay sau khi sửa lỗi: `POST /api/v1/admin/notifications/dlq/replay` với `{"entry_id":"..."}` hoặc `{"limit":20}` (mọi lần replay đều ghi `audit_logs`).

## 4. Xử lý cảnh báo

- **`NotificationDLQNonEmpty`:** Đọc `last_error_by_channel` trong `/dlq`:
  - `401`/`403`/`404`: Token bị thu hồi, webhook bị xóa hoặc bot bị kick khỏi group → cập nhật Vault và đợi ESO refresh (`1h` hoặc force sync).
  - Zalo OA `-216`: `ZaloOAChannel` tự rotate refresh token dưới Redis lock; nếu lặp lại nghĩa là `refresh_token` đã hết hạn hoặc bị dùng ngoài hệ thống → cấp lại cặp token mới trong Vault và xóa key Redis `agentic:notifications:zalo_oa:tokens`.
  - Zalo OA `-213` / `-230`: Người nhận chưa tương tác hoặc hết cửa sổ CS → chuyển sang `ZALO_MODE=bot` cho alert ops.
- **`NotificationDeliveryFailureRate`:** Kiểm tra `circuit.state` tại `/status`. Circuit breaker tự mở `60s` sau `5` lỗi liên tiếp và chỉ cô lập đúng kênh lỗi.

## 5. Xoay secret & bảo trì

- Tạo token Alertmanager mới ≥32 bytes (`openssl rand -hex 32`), cập nhật Vault property `alertmanager_webhook_token`, sync lại `agentic-api-secrets` và `alertmanager-webhook-secret`, rollout `agentic-api` và `alertmanager`.
- Tạm dừng thông báo khi bảo trì hạ tầng: tạo silence trong Alertmanager (`amtool` hoặc UI port-forward `9093`), không tắt `ENABLE_GUARDRAILS`.
