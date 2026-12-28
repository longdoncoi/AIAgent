# Trụ Cột 14 — Quản Trị Dữ Liệu & Phân Quyền Tri Thức Cấp Tài Liệu

> **Đơn vị phụ trách**: Data Governance Lead & Security Architect & Lead RAG Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Thử trực tiếp với Qdrant trên staging. Đối chiếu bộ lọc trước truy hồi và quyền trên kết quả cuối.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **14.1** | **IMPLEMENTED — PENDING STAGING VERIFICATION** | **P0** | Bộ lọc metadata filtering trên Vector Store và Knowledge Graph bắt buộc kiểm tra `tenant_id`, `user_roles`, `department` và ACL của người dùng trước khi trả về các chunk ngữ cảnh, triệt tiêu rủi ro lộ bí mật kinh doanh chéo bộ phận. | [src/agentic/rag/retriever.py](../../src/agentic/rag/retriever.py)<br>[src/agentic/rag/tools.py](../../src/agentic/rag/tools.py)<br>[src/agentic/rag/kg.py](../../src/agentic/rag/kg.py) | Thử chéo tenant, vai trò và phòng ban |
| **14.2** | `[ ]` | **P0** | Khi tài liệu bị đánh dấu thu hồi (deprecated), workflow Temporal (`rag_workflow.py`) phải tự động xóa bỏ các vector embeddings liên quan khỏi Qdrant và làm mới Semantic Cache. | [src/agentic/workflows/rag_workflow.py](../../src/agentic/workflows/rag_workflow.py)<br>[src/agentic/cache/rag_cache.py](../../src/agentic/cache/rag_cache.py) | Đếm kết quả còn lại sau thu hồi |
| **14.3** | `[ ]` | **P1** | Script nạp tri thức (`scripts/ingest.py`) kiểm tra hash MD5/SHA256 của từng file và nội dung chunk, loại bỏ các đoạn văn trùng lặp trước khi tính toán embeddings. | [scripts/ingest.py](../../scripts/ingest.py)<br>[src/agentic/rag/ingestion.py](../../src/agentic/rag/ingestion.py) | So sánh số chunk và bản sao khi nhập lại |
| **14.4** | `[ ]` | **P1** | Quy trình cập nhật chỉ mục xử lý bền bỉ qua Temporal Activity; nếu quá trình embed gặp sự cố mạng, Temporal tự động retry với exponential backoff mà không làm mất dữ liệu. | [src/agentic/workflows/rag_workflow.py](../../src/agentic/workflows/rag_workflow.py) | Đo độ trễ đồng bộ và kiểm tra retry |
| **14.5** | `[ ]` | **P2** | Tài liệu được nạp hoàn tất và sẵn sàng cho Agent trả lời trong vòng tối đa 60 giây sau khi upload. | `scripts/ingest.py` | Đo tuổi dữ liệu và tỷ lệ vượt SLA |

## Sau triển khai

- [ ] **T+1 Giờ**: Xác nhận Temporal CDC pipeline nạp tài liệu mới hoạt động trơn tru trong thời gian cam kết ($< 60$ giây).
- [ ] **T+24 Giờ**: Kiểm toán việc thực thi phân quyền cấp tài liệu (Document-Level RBAC), bảo đảm không có trường hợp truy xuất chéo dữ liệu mật giữa các phòng ban.
- [ ] **T+7 Ngày**: Rà soát và thu hồi các vector embeddings của các tài liệu chính sách đã hết hiệu lực; xác nhận không có chunk trùng lặp hoặc orphan vectors tồn đọng trong Qdrant.
