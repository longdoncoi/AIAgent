# Trụ Cột 2 — Quản Lý Trạng Thái, Bộ Nhớ & Dữ Liệu

> **Đơn vị phụ trách**: Lead Backend Engineer & Database Administrator (DBA)

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Theo [quy trình migration](../../.agents/skills/db-migration/SKILL.md). Tách xóa theo chủ sở hữu khỏi xóa kho dữ liệu của cả tenant.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **2.1** | `[ ]` | **P0** | Thiết lập `prepare_threshold=None` trong connection pool Postgres, loại bỏ hoàn toàn lỗi duplicate statement name khi scale qua PgBouncer transaction pooling. | [src/agentic/memory/short_term.py](../../src/agentic/memory/short_term.py) | Chạy lặp giao dịch qua pool và đếm lỗi |
| **2.2** | `[ ]` | **P0** | Kiểm tra chữ ký HMAC trên toàn bộ payload tuần tự hóa trước khi nạp vào RedisSaver, ngăn ngừa tuyệt đối tấn công deserialization injection. | [src/agentic/memory/redis_saver.py](../../src/agentic/memory/redis_saver.py) | So sánh đọc đúng, sai chữ ký và sau xoay khóa |
| **2.3** | `[ ]` | **P0** | Toàn bộ bảng hệ thống (`long_term_memories`, `checkpoints`, `checkpoint_migrations`, `checkpoint_blobs`, `checkpoint_writes` gồm `task_path`, `audit_logs` gồm `chain_seq`) được quản lý bằng Alembic đến head hiện hành. Trong đó runtime `AUTO_RUN_MIGRATIONS=false` chỉ chạy `check_database_migrations()` read-only fail-closed thay cho `saver.setup()`. | [migrations/](../../migrations)<br>[scripts/migrate_db.py](../../scripts/migrate_db.py) | So sánh revision và số bản ghi trên DB thử |
| **2.4** | `[ ]` | **P1** | Khởi tạo cơ chế trim message tokens theo ngưỡng cấu hình (`max_tokens=4000`), kèm TTL tự động xóa checkpoints quá hạn trên Redis (mặc định 7 ngày). | [src/agentic/memory/short_term.py](../../src/agentic/memory/short_term.py) | Đo TTL, số token và dữ liệu bị cắt |
| **2.5** | `[ ]` | **P1** | `long_term.py` phải tái sử dụng `_get_pg_conn()` từ pool của `short_term.py`, không tạo kết nối TCP mới cho mỗi transaction. | [src/agentic/memory/long_term.py](../../src/agentic/memory/long_term.py) | Theo dõi kết nối trong nhiều lượt ghi LTM |
| **2.6** | `[ ]` | **P1** | Khi Postgres gián đoạn kết nối, LTM tự động ghi nhận dữ liệu vào local SQLite WAL buffer và đồng bộ lại khi Postgres online. | [src/agentic/memory/long_term.py](../../src/agentic/memory/long_term.py) | Đối soát bản ghi khi mất DB và phục hồi |

## Sau triển khai

- [ ] **T+1 Giờ**: Kiểm tra số lượng kết nối đang hoạt động trong PgBouncer pool (`active_clients`, `active_servers`), bảo đảm không có hiện tượng rò rỉ kết nối (connection leak).
- [ ] **T+24 Giờ**: Đánh giá độ ổn định của PostgreSQL Connection Pool (số lượng kết nối hoạt động qua PgBouncer ở chế độ `transaction` duy trì trong định mức 2-20).
- [ ] **T+24 Giờ**: Kiểm tra dung lượng bảng `checkpoints` và `checkpoint_blobs`, xác nhận cơ chế TTL dọn dẹp hoạt động bình thường và chữ ký HMAC-SHA256 trên Redis không phát sinh lỗi validation.
