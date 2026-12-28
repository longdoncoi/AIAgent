# Trụ Cột 3 — Hệ Thống Bộ Đệm Đa Tầng

> **Đơn vị phụ trách**: Performance Lead & Lead Backend Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Kiểm tra [khóa cache](../specifications/protocols-networking.md) với hai tenant, đổi quyền và đổi giá trị số.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **3.1** | `[ ]` | **P0** | Cả RAG Cache và Prompt Cache phải triển khai mô hình 2 tầng: L1 In-Memory LRU (phản hồi $< 1$ms) kết hợp L2 Redis phân tán. Tự động thăng cấp (promote) dữ liệu từ L2 lên L1 khi cache hit. | [src/agentic/cache/rag_cache.py](../../src/agentic/cache/rag_cache.py)<br>[src/agentic/cache/prompt_cache.py](../../src/agentic/cache/prompt_cache.py) | Đo hit, miss và cách ly tenant ở từng tầng |
| **3.2** | `[ ]` | **P0** | System message phải là chuỗi tĩnh ghim ở index 0 (không chứa timestamp/UUID động). Request gắn header cache phù hợp (`X-Cache-Control: ephemeral`) để router vLLM/SGLang tận dụng bộ nhớ GPU. | [src/agentic/cache/kv_cache.py](../../src/agentic/cache/kv_cache.py) | So sánh TTFT với cùng tiền tố khi nguội và ấm |
| **3.3** | `[ ]` | **P1** | Khi tài liệu RAG cập nhật hoặc bị thu hồi, workflow Temporal (`rag_workflow.py`) phải tự động kích hoạt xóa cache tương ứng trên Redis cluster mà không cần restart services. | [src/agentic/workflows/rag_workflow.py](../../src/agentic/workflows/rag_workflow.py) | Đếm kết quả cũ sau cập nhật và xóa |
| **3.4** | `[ ]` | **P1** | Tích hợp đầy đủ Prometheus metrics: `cache_hits_total`, `cache_misses_total` phân biệt theo từng tầng L1 và L2. | [src/agentic/observability/metrics.py](../../src/agentic/observability/metrics.py) | Đối soát bộ đếm với số truy vấn đã gửi |

## Sau triển khai

- [ ] **T+1 Giờ**: Xác nhận tỷ lệ Cache Hit của RAG Cache L1/L2 đạt tối thiểu $\ge 40\%$ trên lưu lượng truy vấn thực tế của người dùng.
- [ ] **T+24 Giờ**: Đánh giá tỷ lệ Cache Hit duy trì ổn định $\ge 65\%$, giảm thiểu 70-80% truy vấn trực tiếp vào Vector Store và tiết kiệm 30-40% lượng token tiêu thụ.
- [ ] **T+24 Giờ**: Xác nhận KV-cache GPU (APC) duy trì hit rate cao trên các `SystemMessage` tĩnh của vLLM.
- [ ] **T+7 Ngày**: Kiểm tra dung lượng RAM của Redis Cache cluster, xác nhận chính sách LRU eviction hoạt động trơn tru không gây tràn bộ nhớ.
