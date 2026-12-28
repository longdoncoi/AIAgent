# Trụ Cột 12 — Tuân Thủ Pháp Lý, Quyền Riêng Tư & Đạo Đức Trí Tuệ Nhân Tạo

> **Đơn vị phụ trách**: Legal Counsel & Data Protection Officer (DPO) & Head of AI Governance

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Dùng dữ liệu thử cô lập trên staging. Đánh giá trích dẫn bằng kết quả release và phân biệt xóa cá nhân với xóa toàn bộ tenant.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **12.1** | **IMPLEMENTED — PENDING STAGING DRILL** | **P0** | Xóa theo chủ sở hữu trên checkpoint, Redis, bộ nhớ dài hạn và cache cá nhân. Chỉ xóa kho Qdrant, đồ thị và tệp nguồn của tenant khi có yêu cầu riêng đúng phạm vi. Dừng an toàn nếu không xác minh được chủ sở hữu hoặc mất backend thiết yếu. | [src/agentic/memory/data_lifecycle.py](../../src/agentic/memory/data_lifecycle.py)<br>[src/agentic/memory/long_term.py](../../src/agentic/memory/long_term.py) | Đối soát từng kho trước và sau xóa, kiểm tra owner khác |
| **12.2** | `[ ]` | **P0** | Hệ thống sử dụng 100% model nội bộ (vLLM, llama.cpp). Đối với bất kỳ API gateway ngoài nào (nếu dùng fallback), phải có văn bản xác nhận thỏa thuận Doanh nghiệp (Enterprise Agreement) cam kết không lưu dữ liệu để train lại model. | [configs/litellm_config.yaml](../../configs/litellm_config.yaml) | Đo dữ liệu còn lưu khi bật chế độ này |
| **12.3** | `[ ]` | **P0** | Mọi thao tác nhạy cảm, lệnh bash, quyết định phê duyệt HITL và input/output được ghi vào audit log bảo mật với `trace_id`, lưu trữ tối thiểu 365 ngày trên cold storage. | [src/agentic/orchestrator/nodes/hitl.py](../../src/agentic/orchestrator/nodes/hitl.py) | Xác minh chuỗi, thử sửa trên bản sao |
| **12.4** | **IMPLEMENTED — PENDING RELEASE EVAL** | **P0** | RAGAgent bắt buộc kèm danh sách nguồn (`doc_id`, `page`, `source`). Finalize node chỉ sử dụng citation đã parse/xác minh, tự gắn lại citation nếu synthesis làm rơi và từ chối trả lời RAG khi không có citation hợp lệ. | [src/agentic/orchestrator/nodes/finalize.py](../../src/agentic/orchestrator/nodes/finalize.py)<br>[src/agentic/rag/tools.py](../../src/agentic/rag/tools.py) | Đếm trích dẫn có nguồn và ca từ chối khi thiếu nguồn |
| **12.5** | `[ ]` | **P1** | Giao diện Web UI và API schema chứa trường disclaimer pháp lý: *"Nội dung do Trí tuệ nhân tạo tạo ra tự động, người dùng cần kiểm chứng lại trước khi áp dụng vào các quyết định quan trọng."* | `src/agentic/core/schemas.py` | Đếm phản hồi có thông báo bắt buộc |
| **12.6** | `[ ]` | **P1** | Output Guardrail tích hợp bộ lọc chặn ngôn từ kích động thù địch, xúc phạm danh dự, hoặc định kiến giới tính, chủng tộc, tôn giáo. | [src/agentic/safety/guardrails.py](../../src/agentic/safety/guardrails.py) | Đo tỷ lệ chặn đúng và chặn nhầm theo nhóm |

## Sau triển khai


- [ ] **T+1 Giờ**: Kiểm tra giao diện người dùng hiển thị đúng thông điệp AI Disclaimer và các phản hồi RAG có trích dẫn nguồn `citations` rõ ràng.
- [ ] **T+24 Giờ**: Rà soát audit log của các truy vấn nhạy cảm và quyết định HITL; kiểm tra ngẫu nhiên 20 phiên tương tác, đảm bảo không có rò rỉ thông tin định danh cá nhân (PII).
- [ ] **T+7 Ngày**: Đánh giá quy trình tiếp nhận và xử lý yêu cầu xóa dữ liệu người dùng (Right to be Forgotten) nếu có phát sinh trong thực tế.
