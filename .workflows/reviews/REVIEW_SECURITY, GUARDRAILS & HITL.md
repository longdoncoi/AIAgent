# Trụ Cột 4 — An Toàn, Bảo Mật & Phòng Thủ Chiều Sâu

> **Đơn vị phụ trách**: SecOps / Security Lead & Cyber Security Architect

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Theo [quy trình HITL](../specifications/safety-hitl.md). Kiểm chứng staging với hai danh tính độc lập và kiểm tra phân tách khóa ký.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **4.1** | `[ ]` | **P0** | Bộ lọc đầu vào phải nhận diện và chặn đứng các mẫu injection phổ biến (system prompt override, roleplay jailbreak, base64 payload). | [src/agentic/safety/guardrails.py](../../src/agentic/safety/guardrails.py) | Đếm mẫu chặn đúng và chặn nhầm |
| **4.2** | `[ ]` | **P0** | MCP `code_exec_server` chạy mã Python/Bash hoàn toàn trong container gVisor/Docker không có quyền root (`non-root user`), read-only rootfs, cấm truy cập mạng host. | [src/agentic/tools/servers/code_exec_server.py](../../src/agentic/tools/servers/code_exec_server.py) | Đối chiếu giới hạn và lưu lượng ra bị chặn |
| **4.3** | `[ ]` | **P0** | Step `high` bắt buộc `interrupt()` và checkpoint. Supervisor ký step capability bằng Ed25519; agent chỉ được attenuate thành call capability một lần, ràng buộc exact arguments; MCP xác minh public key, parent binding, TTL và nonce, từ chối step token/replay/tampering. | [src/agentic/orchestrator/nodes/hitl.py](../../src/agentic/orchestrator/nodes/hitl.py)<br>[src/agentic/safety/approvals.py](../../src/agentic/safety/approvals.py)<br>[src/agentic/tools/servers/security.py](../../src/agentic/tools/servers/security.py) | Thử duyệt, từ chối, đổi đối số và phát lại. Đếm tác động |
| **4.4** | `[ ]` | **P0** | Dùng buffer trượt để phát hiện và che giấu (redact) số CMND/CCCD, email, token API trước khi stream ra client. | [src/agentic/safety/guardrails.py](../../src/agentic/safety/guardrails.py)<br>[src/agentic/core/redaction.py](../../src/agentic/core/redaction.py) | Chia PII giữa các đoạn và đếm rò rỉ |
| **4.5** | `[ ]` | **P0** | Khai báo danh sách domain nguồn cụ thể (`allowed_origins`). Nghiêm cấm wildcard `*` trên môi trường Production khi bật `allow_credentials: true`. | [src/agentic/api/main.py](../../src/agentic/api/main.py)<br>[src/agentic/core/config.py](../../src/agentic/core/config.py) | So sánh origin cho phép và bị cấm |
| **4.6** | `[ ]` | **P1** | File cấu hình `policies.yaml` phân bổ rõ ràng: `ChatAgent` không có tool thực thi lệnh; `CodingAgent` chỉ có tool đọc repo & chạy code trong sandbox. | [configs/policies.yaml](../../configs/policies.yaml) | Thử sai agent và công cụ chưa khai báo |

## Sau triển khai

- [ ] **T+1 Giờ**: Giám sát log của Input Guardrail và Tool Guardrail, kiểm tra xem có phát sinh false positive đối với các câu lệnh hợp lệ của người dùng không.
- [ ] **T+24 Giờ**: Xem xét các tác vụ chờ duyệt Human-in-the-Loop trên dashboard quản trị (bảo đảm không có yêu cầu nào bị treo quá SLA 15 phút).
- [ ] **T+24 Giờ**: Rà soát nhật ký phân tích bảo mật để phát hiện sớm các đợt thăm dò tấn công prompt injection hoặc bypass guardrail.
- [ ] **T+7 Ngày**: Kiểm toán định kỳ danh sách quyền gọi công cụ (Tool Allowlist) và xem xét nhật ký các hành động bị từ chối phê duyệt.
