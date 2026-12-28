# Trụ Cột 11 — Chiến Lược Kiểm Thử Toàn Diện & Đảm Bảo Chất Lượng Phần Mềm

> **Đơn vị phụ trách**: QA Lead & Principal Test Engineer & Backend Tech Lead

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

`make test` phải đạt [ngưỡng CI](../../scripts/check_coverage_thresholds.py) và các ngưỡng PRR riêng. PRR yêu cầu ít nhất 110 ca đạt, không có ca lỗi, orchestrator/agents ≥85% dòng và caching/safety/security ≥90% dòng. Giải trình mọi ca bỏ qua.

Theo [diễn tập thật](../../docs/runbooks/live-release-verification.md). Với 100 người dùng, tăng 10 người/giây trong giai đoạn khởi động, chạy ít nhất 5 phút. Yêu cầu lỗi <0,1%, p95 <2500 ms, p99 <4500 ms và không cạn pool. Đo tải 100 req/s ở cổng 5 riêng.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **11.1** | `[ ]` | **P0** | Toàn bộ dự án đạt $\ge 85\%$ Line Coverage và $\ge 80\%$ Branch Coverage. Module `core/` đạt $\ge 95\%$. Không có untested regression trong các bản commit mới. | [pyproject.toml](../../pyproject.toml)<br>`tests/` | Ghi số test đạt, lỗi, bỏ qua và coverage theo phạm vi |
| **11.2** | `[ ]` | **P0** | Có đầy đủ 4 tầng kiểm thử riêng biệt: Unit (`tests/unit/`), Integration (`tests/integration/`), E2E (`tests/e2e/`), và Load (`tests/load/`). Các tầng độc lập, chạy được riêng lẻ. | [tests/](../../tests) | Đối chiếu số ca từng tầng với báo cáo |
| **11.3** | `[ ]` | **P0** | Đã kiểm thử thành công các kịch bản: (1) Sập Redis $\rightarrow$ chuyển sang L1 In-Memory; (2) vLLM GPU lỗi $\rightarrow$ Circuit Breaker kích hoạt sang llama.cpp CPU; (3) Temporal worker retry. | [tests/integration/test_chaos_resilience.py](../../tests/integration/test_chaos_resilience.py) | Đo tác động khi mất Redis, worker và LLM chậm |
| **11.4** | `[ ]` | **P0** | Kịch bản Locust mô phỏng 100 người dùng đồng thời trong tối thiểu 5 phút; kiểm tra không có lỗi `Too many open files`, tỷ lệ lỗi $< 0.1\%$, P95 $< 2.5s$, P99 $< 4.5s$. | [tests/load/locustfile.py](../../tests/load/locustfile.py) | Ghi số người dùng, thời lượng, lỗi, p95, p99 và số kết nối |
| **11.5** | `[ ]` | **P1** | Toàn bộ gói tin A2A Task và MCP Tool arguments được validate bằng Pydantic v2. Mọi trường hợp gửi sai schema phải trả về lỗi `422 Unprocessable Entity` có cấu trúc. | `src/agentic/core/schemas.py`<br>[src/agentic/a2a/cards.py](../../src/agentic/a2a/cards.py) | So sánh payload hợp lệ và sai schema |
| **11.6** | `[ ]` | **P1** | Không có bài test nào phụ thuộc mạng internet ngoài. Mọi external API (LiteLLM, vLLM) được cấu hình mock rõ ràng hoặc dùng test fixture cục bộ. Flaky rate $= 0\%$. | [tests/conftest.py](../../tests/conftest.py) | Lặp cùng ca với seed cố định và đếm lỗi |

## Sau triển khai

- [ ] **T+1 Giờ**: Đối soát tỷ lệ lỗi thực tế trên Production so với kết quả Load Test ($< 0.05\%$).
- [ ] **T+24 Giờ**: Giám sát độ trễ phản hồi P95/P99 thực tế của người dùng, xác nhận nằm trong phạm vi SLA kiểm thử (P95 $< 2.5s$, P99 $< 4.5s$).
- [ ] **T+7 Ngày**: Tổng hợp các edge cases và lỗi phát sinh trong tuần đầu tiên để bổ sung test cases vào bộ Regression Test Suite.
