# Trụ Cột 1 — Kiến Trúc Phân Tầng & Ranh Giới Giao Thức

> **Đơn vị phụ trách**: Chief AI Architect & Lead Backend Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Dùng [bản đồ mô-đun](../../Architecture.md) để chọn đúng ranh giới. Xác minh discovery và sự kiện SSE trên dịch vụ đang chạy.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **1.1** | `[ ]` | **P0** | Tầng trên chỉ gọi tầng dưới qua interface. Kernel `src/agentic/core/` tuyệt đối độc lập, không import bất kỳ module nào thuộc `api`, `orchestrator`, `agents`, `rag`, `tools`, `memory`. | [src/agentic/core/](../../src/agentic/core) | `make architecture` và số vi phạm |
| **1.2** | `[ ]` | **P0** | Mọi Agent Pod (`api`, `chat`, `rag`, `coding`) không lưu state cục bộ trong biến toàn cục hay bộ nhớ tiến trình. Mọi trạng thái phiên đều được lưu ra Postgres/Redis ngoại vi. | `src/agentic/orchestrator/state.py` | Số phiên tiếp tục đúng sau khi đổi pod |
| **1.3** | `[ ]` | **P0** | Giao tiếp giữa Supervisor và Sub-Agents qua Official `a2a-sdk` JSON-RPC 2.0 (HTTP/SSE) đúng cổng (`9100`: Chat, `9101`: RAG, `9102`: Coding). `AgentCard` được khai báo đầy đủ danh mục capabilities (`/.well-known/agent-card.json` & `/a2a/card`). | [src/agentic/a2a/cards.py](../../src/agentic/a2a/cards.py)<br>[src/agentic/a2a/client.py](../../src/agentic/a2a/client.py) | So khớp card, message/send và stream |
| **1.4** | `[ ]` | **P0** | Công cụ FastMCP chạy độc lập trên các cổng (`9001`: code exec, `9002`: repo, `9003`: web search). Phân quyền Allowlist nghiêm ngặt tại `policies.yaml` (Sub-agent không thể gọi tool ngoài danh sách cấp phép). | [configs/policies.yaml](../../configs/policies.yaml)<br>[src/agentic/tools/mcp_client.py](../../src/agentic/tools/mcp_client.py) | Đếm yêu cầu hợp lệ và bị từ chối theo agent |
| **1.5** | `[ ]` | **P1** | Các tác vụ nặng về CPU/Disk I/O của LlamaIndex, BM25, Cross-Encoder phải được bọc trong `asyncio.to_thread()`, không làm block event loop chính của FastAPI. | [src/agentic/rag/tools.py](../../src/agentic/rag/tools.py) | Đo độ trễ event loop khi truy hồi |
| **1.6** | `[ ]` | **P1** | Sử dụng singleton `httpx.AsyncClient` với cấu hình pool tối ưu (`max_keepalive_connections=50`, `max_connections=200`, `keepalive_expiry=30.0`), triệt tiêu chi phí handshake TCP/SSL. | [src/agentic/a2a/client.py](../../src/agentic/a2a/client.py) | Đo số socket và lỗi pool trước, trong và sau tải |

## Sau triển khai

- [ ] **T+1 Giờ**: Kiểm tra tỷ lệ lỗi ngắt kết nối bất thường của luồng SSE Stream (`Premature close` / `Broken pipe`) $< 0.01\%$.
- [ ] **T+1 Giờ**: Xác nhận 100% endpoints `/healthz` và `/readyz` phản hồi HTTP 200 OK dưới tải người dùng thực tế.
- [ ] **T+24 Giờ**: Đánh giá trạng thái socket và pool connection của A2A Client (`httpx.AsyncClient`), bảo đảm các kết nối được tái sử dụng hoàn toàn, không có hiện tượng rò rỉ socket connection (`ESTABLISHED` sockets duy trì ổn định trong pool).
