# Trụ Cột 7 — Hạ Tầng Kubernetes, Điều Phối & Tính Sẵn Sàng Cao

> **Đơn vị phụ trách**: Principal SRE & Cloud Infrastructure Architect

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Dùng `kubectl kustomize` cho production và production-ha. Xác nhận thêm trên cụm đã được phép kiểm tra.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **7.1** | `[ ]` | **P0** | Triển khai độc lập: 1 API Supervisor Deployment, 3 Sub-Agent Deployments (`chat`, `rag`, `coding`), 3 MCP Tool Deployments (`code-exec`, `repo`, `web-search`). | [deploy/k8s/deployment.yaml](../../deploy/k8s/deployment.yaml) | Render hai overlay và đối chiếu workload |
| **7.2** | `[ ]` | **P0** | Tất cả các Pods phải khai báo đầy đủ Liveness (`/healthz`) và Readiness (`/readyz`) Probes với initialDelaySeconds và periodSeconds hợp lý, ngăn chặn traffic vào pod chưa sẵn sàng. | [deploy/k8s/deployment.yaml](../../deploy/k8s/deployment.yaml) | Kiểm tra mã probe khi mất từng phụ thuộc |
| **7.3** | `[ ]` | **P0** | Mọi container phải cấu hình rõ ràng `resources.requests` và `resources.limits` cho cả CPU và RAM, loại bỏ rủi ro tranh chấp hoặc OOMKilled trên node. | [deploy/k8s/deployment.yaml](../../deploy/k8s/deployment.yaml) | Đo bộ nhớ đỉnh và số lần OOM |
| **7.4** | `[ ]` | **P0** | `NetworkPolicy` chỉ cho phép ingress/monitoring vào API Supervisor, API gọi Sub-agents, Sub-agents gọi đúng MCP servers được cấp phép (loại trừ `rag`). Istio `PeerAuthentication` thuần chế độ `STRICT` toàn namespace (không có ngoại lệ `PERMISSIVE`). | [deploy/k8s/network-policy.yaml](../../deploy/k8s/network-policy.yaml)<br>[deploy/k8s/istio-security.yaml](../../deploy/k8s/istio-security.yaml) | Đếm kết nối được phép và bị từ chối theo principal |
| **7.5** | `[ ]` | **P0** | Không lưu trữ secret dạng plain-text trong Git hay ConfigMap. Sử dụng `ExternalSecret` đồng bộ tự động từ HashiCorp Vault hoặc AWS Secrets Manager. | [deploy/k8s/external-secret.yaml](../../deploy/k8s/external-secret.yaml) | Đối chiếu quyền từng vai trò mà không in secret |
| **7.6** | `[ ]` | **P1** | HPA được kích hoạt cho API và các Sub-Agents (Target CPU: 75%, Target Memory: 80%, Min: 2, Max: 10 replicas). | [deploy/k8s/deployment.yaml](../../deploy/k8s/deployment.yaml) | Đo số replica và độ trễ khi tăng và hạ tải |
| **7.7** | `[ ]` | **P1** | Temporal Server (`7233`) hoạt động ổn định; Temporal Worker (`worker.py`) expose HTTP `/healthz` & `/readyz` trên `:9105`, hỗ trợ graceful shutdown và sẵn sàng nhận job CDC/workflow. | [src/agentic/workflows/worker.py](../../src/agentic/workflows/worker.py) | Khởi động lại worker, đếm tác động trùng |

## Sau triển khai

- [ ] **T+15 Phút**: Xác nhận 100% Pods ở trạng thái `Running` (`kubectl get pods -l tier=l1-interface -n default`).
- [ ] **T+15 Phút**: Xác nhận không có hiện tượng `CrashLoopBackOff`, `OOMKilled` hoặc khởi động lại bất thường.
- [ ] **T+15 Phút**: Ingress và chứng chỉ TLS Certificate hoạt động bình thường, mã phản hồi HTTP `200` từ `/healthz`.
- [ ] **T+24 Giờ**: Đánh giá độ ổn định của Pods sau chu kỳ tự động điều chỉnh HPA (Autoscaling scale-up và scale-down).
