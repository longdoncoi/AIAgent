# Trụ Cột 9 — Quy Trình CI/CD, Chuỗi Cung Ứng & Triển Khai GitOps

> **Đơn vị phụ trách**: DevOps Engineer & CI/CD Pipeline Architect

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Theo [quy trình hai commit](../../docs/runbooks/github-governance.md). Triển khai production chỉ đồng bộ thủ công sau attestation và phê duyệt.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **9.1** | `[ ]` | **P0** | Toàn bộ code trong `src/`, `evals/`, `scripts/` và `tests/` phải vượt qua `ruff check`; code vận hành trong `src/`, `evals/`, `scripts/` phải vượt qua `mypy` không còn bất kỳ lỗi type hints nào. | [pyproject.toml](../../pyproject.toml) | `make lint` và số lỗi từng công cụ |
| **9.2** | `[ ]` | **P0** | Gitleaks `8.30.1` đã kiểm checksum quét toàn bộ reachable Git history; exception chỉ dùng fingerprint đã review. `pip-audit` không phát hiện lỗ hổng trong graph production đã khóa. | [.gitleaks.toml](../../.gitleaks.toml)<br>[.gitleaksignore](../../.gitleaksignore)<br>[pyproject.toml](../../pyproject.toml) | Chạy `make audit` và báo cáo Gitleaks đã che dữ liệu |
| **9.3** | `[ ]` | **P0** | Images `api`, `agent`, `mcp` phải đạt Trivy với 0 lỗi CRITICAL/HIGH theo policy và mỗi image có artifact CycloneDX SBOM lưu 90 ngày. | [.github/workflows/ci.yml](../../.github/workflows/ci.yml) | Đối chiếu Trivy HIGH, CRITICAL và SBOM theo digest |
| **9.4** | `[ ]` | **P0** | Cấm `:latest`; deployment trỏ commit SHA/digest. Release build phải xuất BuildKit SBOM + provenance `mode=max`, ký keyless Cosign trên digest và verify ngay theo OIDC identity của workflow. | [.github/workflows/ci.yml](../../.github/workflows/ci.yml)<br>[deploy/k8s/deployment.yaml](../../deploy/k8s/deployment.yaml) | Xác minh chữ ký, nguồn gốc và digest |
| **9.5** | `[ ]` | **P1** | Khai báo ArgoCD Application (`agentic-platform-prod`) để phát hiện drift; không cấu hình `automated`, `prune` hay `selfHeal`. Production đồng bộ thủ công sau attestation hai commit và phê duyệt Release Board, sau đó bắt buộc đạt `Synced` & `Healthy`. | [deploy/k8s/argocd-application.yaml](../../deploy/k8s/argocd-application.yaml) | Đối chiếu manifest với trạng thái sau duyệt |

## Sau triển khai

- [ ] **T+15 Phút**: Xác nhận trạng thái ứng dụng trên ArgoCD là `Synced` và `Healthy`, không phát hiện lệch cấu hình (no configuration drift).
- [ ] **T+24 Giờ**: Xác nhận toàn bộ container images đang chạy trên production đều mang immutable commit SHA, không có image nào bị pull lại từ tag `:latest`.
- [ ] **T+7 Ngày**: Rà soát nhật ký audit trail của pipeline CI/CD và GitOps repo, đảm bảo mọi đợt deploy đều có PR và code review được phê duyệt đầy đủ.
