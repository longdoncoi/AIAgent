# Đánh giá sẵn sàng phát hành (PRR)

Với một vấn đề, chỉ mở trụ cột liên quan và tìm theo ID. Khi phát hành, dùng đủ 14 trụ cột và 4 quy trình quản trị.
Điều kiện tối thiểu gồm 44/44 P0, ít nhất 25/27 P1 và điểm tổng ≥95%. Một P0 chưa đạt buộc dừng phát hành.

## 1. Ghi nhận kết quả

- Mỗi ID cần SHA, môi trường, thời gian UTC, lệnh hoặc kịch bản, cỡ mẫu, ngưỡng, số đo và đường dẫn đến kết quả đã che dữ liệu nhạy cảm.
- Khi sửa mã, kèm [phép đo trước và sau](../coding-workflow.md). Tách kết quả cục bộ, smoke và xác minh trên cụm thật.
- Phân biệt lỗi, bỏ qua và chưa đo. Kết quả cũ, ghi chú triển khai và ô trống không xác nhận đạt. Đối chiếu yêu cầu riêng của PRR và CI độc lập.

## 2. Trụ cột kỹ thuật

| ID | Checklist | P0/P1/P2 | Trọng số |
| --- | --- | --- | --- |
| **01** | [Kiến Trúc & Giao Thức](REVIEW_ARCHITECTURE%20&%20PROTOCOLS.md) | 4/2/0 | 8% |
| **02** | [Bộ Nhớ & Dữ Liệu](REVIEW_STATE,%20MEMORY%20&%20PERSISTENCE.md) | 3/3/0 | 8% |
| **03** | [Bộ Đệm Đa Tầng](REVIEW_MULTI-TIER%20CACHING%20SUBSYSTEM.md) | 2/2/0 | 7% |
| **04** | [Bảo Mật & HITL](REVIEW_SECURITY,%20GUARDRAILS%20&%20HITL.md) | 5/1/0 | 10% |
| **05** | [Cổng Mô Hình (LLM)](REVIEW_MODEL%20GATEWAY%20&%20INFERENCE.md) | 2/2/0 | 8% |
| **06** | [Chất Lượng Tác Tử (AI)](REVIEW_QUALITY%20GATES%20-%20DEEPEVAL%20&%20RAGAS.md) | 3/2/0 | 10% |
| **07** | [Kubernetes & SRE](REVIEW_KUBERNETES%20&%20SRE.md) | 5/2/0 | 8% |
| **08** | [Giám Sát & Cảnh Báo](REVIEW_OBSERVABILITY%20&%20ALERTING.md) | 2/2/0 | 7% |
| **09** | [CI/CD & GitOps](REVIEW_CI-CD%20&%20GITOPS.md) | 4/1/0 | 5% |
| **10** | [Vận Hành & Khôi Phục](REVIEW_SRE%20&%20DISASTER%20RECOVERY.md) | 2/2/0 | 5% |
| **11** | [Chiến Lược Test & QA](REVIEW_TESTING%20&%20QA%20STRATEGY.md) | 4/2/0 | 8% |
| **12** | [Pháp Lý & Đạo Đức AI](REVIEW_COMPLIANCE,%20PRIVACY%20&%20AI%20ETHICS.md) | 4/2/0 | 6% |
| **13** | [Quản Trị Chi Phí (FinOps)](REVIEW_FINOPS%20&%20COST%20GOVERNANCE.md) | 2/2/1 | 5% |
| **14** | [Quản Trị Tri Thức RAG](REVIEW_DATA%20GOVERNANCE%20&%20RAG%20RBAC.md) | 2/2/1 | 5% |

## 3. Quản trị

- [Quy Chuẩn Kiểm Định & Phân Quyền RACI](REVIEW_GOVERNANCE%20&%20AUDIT%20STANDARDS.md)
- [Quy Trình 5 Cổng Diễn Tập Trước Giờ G](REVIEW_PRE-FLIGHT%20STAGE%20GATES.md)
- [Quản Trị Giám Sát Sau Triển Khai (Hypercare)](REVIEW_HYPERCARE%20&%20INCIDENT%20ESCALATION.md)
- [Biên Bản Nghiệm Thu & Phê Chuẩn Go-Live](REVIEW_SIGN-OFF%20&%20GO-LIVE%20APPROVAL.md)

## 6. Bằng chứng và phê chuẩn

### 6.1 Đối chiếu tự động

`make prr-evidence` ghi chẩn đoán kể cả khi thất bại. Kiểm tra mã thoát, SHA và từng bước của artifact CI cùng lần chạy.
Trạng thái `AUTO-EVIDENCE PENDING REVIEW BOARD` không cấp phép phát hành. Không dùng bản latest.json cũ thay artifact.
Yêu cầu `make eval-release` với hệ thống thật và [hồ sơ diễn tập](../../docs/runbooks/live-release-verification.md).

### 6.2 Bằng chứng cần thu trên môi trường đích

Kiểm chứng riêng quyền xóa theo chủ sở hữu (12.1), trích dẫn (12.4), RBAC (14.1), quyền ký (4.3/4.6), hạn mức và cảnh báo (13.1/13.5), khôi phục WAL/PITR (10.2).
[Bản ghi tháng 11/2026](../../.memory/archive/prr-2026-11.md) chỉ phục vụ điều tra lịch sử.
### 6.3 Bảng Chữ Ký Phê Chuẩn Của Hội Đồng Đánh Giá (Release Board)

> **9 ô chữ ký dưới đây để trống — chờ ký bởi Release Board.** Không được tự động điền tên, ngày hay "PASSED".

| # | Vai Trò (RACI) | Đại Diện | Quyết Định (Go / Waiver / No-Go) | Chữ Ký | Ngày (UTC) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Chief AI Architect (A) | Lead Architect | ____________ | ____________ | ____________ |
| 2 | Lead AI/Backend Engineer (R) | Backend Tech Lead | ____________ | ____________ | ____________ |
| 3 | QA / Test Engineering Lead (R/A) | Head of QA | ____________ | ____________ | ____________ |
| 4 | SecOps / Security Lead (C) | Head of Cyber Security | ____________ | ____________ | ____________ |
| 5 | Legal Counsel & DPO (C/A) | Legal & DPO Lead | ____________ | ____________ | ____________ |
| 6 | FinOps / Cloud Cost Lead (C) | FinOps Lead | ____________ | ____________ | ____________ |
| 7 | Data Governance Lead (R) | Data Governance Lead | ____________ | ____________ | ____________ |
| 8 | Principal SRE / DevOps (R/A) | Principal SRE | ____________ | ____________ | ____________ |
| 9 | Product Owner (I) | Product Manager | ____________ | ____________ | ____________ |

*Chuyển tiếp theo giao thức hai commit: Hội đồng ký source commit `C`; tạo commit attestation `A` chỉ thêm/sửa `evidence/signoff/release-board.json` với `commit_sha=C`; sau đó mới tạo release tag trỏ vào `A`. CI bắt buộc `parent(A)=C`, diff của `A` chỉ có đúng tệp biên bản, và PRR artifact phải thuộc `A`. Nếu có bất kỳ thay đổi code/config nào sau `C`, phải hủy attestation và tái thẩm định từ commit nguồn mới.*
