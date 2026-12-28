# Năm cổng kiểm tra phát hành

Thực hiện lần lượt trên cùng ứng viên phát hành. Ghi [bằng chứng theo ID](REVIEW.md) tại từng cổng.
Dừng khi có P0 chưa giải quyết. Ghi rõ bước chưa chạy, nguyên nhân và người phụ trách.

| Cổng | Phụ trách | Điều kiện chuyển bước |
| --- | --- | --- |
| 1. Mã và phụ thuộc | DevOps, Backend | [Kiểm tra PR](../pr-preflight.md) và trụ cột 9. Không có lỗi lint, type hay lỗ hổng Critical. |
| 2. Kiểm thử và phục hồi | QA, SRE | `make test` đạt cả ngưỡng CI và [tiêu chí PRR riêng](REVIEW_TESTING%20&%20QA%20STRATEGY.md). Xác minh khả năng chịu lỗi. |
| 3. Chất lượng AI | AI Evaluation | [Đánh giá thật](../../.agents/skills/eval-quality-gates/SKILL.md) đạt mọi ngưỡng của trụ cột 6 và cấu hình phát hành. |
| 4. Dữ liệu | DBA, Backend | [Migration](../../.agents/skills/db-migration/SKILL.md) lên đúng head ở môi trường diễn tập. Kiểm tra pool, chữ ký và khôi phục theo trụ cột 2, 10. |
| 5. Tích hợp và tải | Kiến trúc, SecOps, QA | [Diễn tập](../../docs/runbooks/live-release-verification.md) gồm SSE, HITL, soak, tải, chaos và PITR. Đo riêng 100 req/s với p99 <2,5 giây. |

Chuyển kết quả cho [hội đồng](REVIEW_SIGN-OFF%20&%20GO-LIVE%20APPROVAL.md). Không tự ký hoặc điền trạng thái đạt.
