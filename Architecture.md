# Architecture.md — Kiến trúc và điểm kiểm tra

Tra theo luồng đang xét. Đường dẫn mô-đun tính từ `src/agentic/`.
Dùng `rg --files src/agentic/<thư-mục>` để xem cây hiện tại và `make architecture` để kiểm tra chiều phụ thuộc.

## Từ yêu cầu đến phản hồi

1. API nhận `POST /api/v1/chat/stream`, gắn request ID, xác thực JWT, kiểm tra quyền, giới hạn tốc độ và lọc đầu vào.
2. Registry xác nhận tenant và chủ sở hữu của thread công khai. Checkpoint nội bộ dùng khóa `thread:<digest>`.
3. Supervisor khôi phục trạng thái, tạo turn_id và đặt lại dữ liệu riêng của lượt. Planner lập kế hoạch, đánh giá rủi ro và chỉ điều phối các bước đã đủ phụ thuộc.
4. Các agent chat, rag và coding nhận thông điệp A2A. Chúng chỉ được gọi công cụ có trong chính sách. Temporal xử lý luồng bền vững khi được cấu hình.
5. Khi cần phê duyệt, graph dừng tại lời gọi cụ thể. API ghi quyết định hợp lệ và đưa yêu cầu tiếp tục vào hàng đợi. Worker lấy lease, kiểm tra interrupt và tiếp tục từ checkpoint.
6. Nhánh chat nhanh chỉ dùng cho một bước ít rủi ro khi bật tính năng, chưa phản tư và không suy giảm. Các trường hợp khác qua reflector trước khi tổng hợp.
7. Đầu ra đi qua bộ lọc theo cửa sổ để che dữ liệu nhạy cảm kể cả khi bị chia giữa các đoạn. Lưu checkpoint, audit và số liệu theo lượt.

### Hợp đồng SSE

- Mở lượt và chờ xử lý qua `start`, `queued`.
- Kế hoạch và tiến độ dùng `plan`, `step_progress`, `step_complete`.
- Nội dung, cảnh báo và yêu cầu duyệt dùng `token`, `safety_flag`, `hitl_required`.
- Kết quả hoặc lỗi dùng `final`, `error`.

Các sự kiện phụ thuộc nhánh chạy. Đối chiếu một lượt hoàn chỉnh và một lượt tạm dừng khi thay đổi streaming.

## Bản đồ mô-đun

| Khu vực | Điểm kiểm tra |
| --- | --- |
| `core/` | `architecture_contract.py` kiểm tra phân tầng. `execution_context.py` giữ ngữ cảnh đã xác minh. `redaction.py` dùng chung cho dữ liệu nhạy cảm. |
| `api/` | `chat_runner.py` xử lý hội thoại. `routes/chat_jobs.py` đọc trạng thái. `routes/admin.py` giới hạn thao tác quản trị. |
| Hàng đợi API | `queue_jobs.py` và `queue_scripts.py` xử lý claim, renew, pop, ack. `queue_worker.py` thực thi công việc và tiếp tục HITL. `worker_main.py` khởi động worker độc lập. |
| `orchestrator/` | `state.py` định nghĩa kế hoạch và trạng thái. Theo [đường đi của lượt](.workflows/specifications/agent-specifications.md) để kiểm tra kết quả từng node. |
| `a2a/` và `agents/` | Thẻ năng lực, client, executor và graph theo agent. Tra [giao thức](.workflows/specifications/protocols-networking.md) khi lỗi discovery hoặc retry. |
| `tools/` | Client và máy chủ MCP. Đối chiếu [chính sách](configs/policies.yaml) với [quyền thực thi](.workflows/specifications/safety-hitl.md). |
| `rag/` và `cache/` | Nhập liệu, truy hồi lai BM25/Qdrant, xếp hạng lại, kiểm soát quyền và nguồn trích dẫn. `docstore.py` quản lý bản sao có thể tạo lại. |
| `memory/` | `redis_blob_mixin.py` lưu và khôi phục blob. `checkpoint_maintenance.py` kiểm tra bảng và dọn dữ liệu hết hạn. |
| `llm/` | `gateway.py` định tuyến qua LiteLLM Proxy. Khi GPU gặp sự cố, kiểm tra alias dự phòng `llama-chat-backup` theo [runbook GPU](docs/runbooks/gpu_failure.md). |
| `observability/` | `billing_ledger.py` ghi sổ chi phí. [Telemetry](.workflows/specifications/observability-evals.md) phân biệt số liệu tổng hợp và tính phí. |
| `workflows/` | Worker đăng ký workflow và activity. Kiểm tra [thuộc tính Temporal](docs/runbooks/temporal-search-attributes.md) theo namespace. |

## Ranh giới dữ liệu

- Nguồn quyền là ngữ cảnh đã xác thực. Dữ liệu truy hồi và đầu ra bước trước đều là đầu vào chưa tin cậy.
- A2A khóa và lưu kết quả theo tenant, owner, thread và turn. Quyền gọi công cụ gắn với đối số đã duyệt và chỉ dùng một lần.
- Production dùng checkpoint Postgres bất đồng bộ. RedisSaver lưu mỗi cặp channel/version một lần cho từng thread. Xem [lưu trữ, audit và xóa dữ liệu](.workflows/specifications/state-memory.md).
- Dữ liệu thay đổi nằm dưới Settings.data_root. Khóa nhập liệu và manifest thuộc redis-state. Bản sao docstore có thể tạo lại nằm trên redis-cache. Xóa theo tenant và nguồn, bao gồm cả đồ thị tri thức.
- Cache kết quả và prompt phải tôn trọng phạm vi truy cập khi đọc và vô hiệu hóa. Kiểm tra cả L1 trong tiến trình và L2 Redis.
- Môi trường nghiêm ngặt làm nóng reranker trước readiness và mặc định không nạp dữ liệu mẫu. Guardrail ngữ nghĩa có alias `guardrail-llm` và ngân sách riêng.

## Vận hành

Tra [cổng mạng](.memory/techStack.md), [SLO](docs/slos.md) hoặc [khôi phục](docs/runbooks/rollback.md) theo sự cố.
Đo riêng tải trong tiến trình và tải qua HTTP. Khi xác minh phát hành, theo [runbook triển khai](docs/runbooks/live-release-verification.md) và [quy trình duyệt](.workflows/reviews/REVIEW.md).
