# Trụ Cột 10 — Vận Hành, SRE Runbook & Khôi Phục Thảm Họa

> **Đơn vị phụ trách**: Incident Commander & Lead SRE Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Theo [rollback](../../docs/runbooks/rollback.md) và [diễn tập thật](../../docs/runbooks/live-release-verification.md). Bản sao logic hoặc smoke không chứng minh PITR.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **10.1** | `[ ]` | **P0** | Có runbook rollback chi tiết: Rollback GitOps commit qua ArgoCD CLI hoặc `kubectl rollout undo`, thời gian hoàn nguyên $< 3$ phút. | `docs/runbooks/rollback.md` | Đo từ lúc bắt đầu đến khi phục vụ ổn định |
| **10.2** | `[ ]` | **P0** | PostgreSQL production bật WAL Archiving về object storage (`RPO = 0`); kịch bản khôi phục và kiểm chứng SHA-256 + `verify_audit_chain` được chuẩn hóa qua `scripts/restore_drill.py` (`--smoke` trong CI và `--pg-dump` / `--qdrant-snapshot` trên staging). | `deploy/k8s/backup.yaml`<br>[scripts/restore_drill.py](../../scripts/restore_drill.py) | Ghi RPO và RTO thực tế khi khôi phục WAL |
| **10.3** | `[ ]` | **P1** | CronJob `agentic-qdrant-backup` sao lưu định kỳ trên PVC `agentic-qdrant-backups` (streaming SHA-256 + offsite upload fail-closed + dọn 14 ngày) và diễn tập nạp lại qua `scripts/restore_drill.py --qdrant-snapshot`. | `deploy/scripts/backup_qdrant.sh`<br>`deploy/k8s/backup.yaml` | Đối chiếu checksum và số tài liệu sau restore |
| **10.4** | `[ ]` | **P1** | Đủ SOP cho GPU outage (`ModelCircuitBreakerTripped` kèm `agent_model_proxy_fallback_total`), rollback GitOps (`agentic:checkpoint:*` trong Redis) và mục tiêu SLOs. | `docs/runbooks/gpu_failure.md`<br>`docs/runbooks/rollback.md`<br>`docs/slos.md` | Đo thời gian phát hiện, chuyển tuyến và hồi phục |

## Sau triển khai

- [ ] **T+24 Giờ**: Xác nhận bản backup snapshot tự động đầu tiên của PostgreSQL WAL và Qdrant collection đã được tạo và lưu trữ an toàn trên object storage độc lập.
- [ ] **T+7 Ngày**: Thực hiện diễn tập khôi phục thảm họa định kỳ (DR Simulation) từ bản backup snapshot trên môi trường staging; kiểm chứng thời gian khôi phục dịch vụ (RTO $< 15$ phút) và mục tiêu điểm khôi phục (RPO $= 0$).
