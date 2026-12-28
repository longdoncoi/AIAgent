# Trụ Cột 6 — Cổng Đánh Giá Chất Lượng Tác Tử

> **Đơn vị phụ trách**: AI Evaluation Lead & Data Quality Engineer

[Quy tắc bằng chứng và chữ ký](REVIEW.md) · Các trạng thái cũ cần xác minh lại theo SHA.

Dùng [eval-quality-gates](../../.agents/skills/eval-quality-gates/SKILL.md) và `make eval-release` trên hệ thống thật. Báo riêng kết quả smoke. Các ngưỡng dưới đây là mức tối thiểu của PRR. Kiểm tra thêm `quality_gates` và `ragas_gates` trong cấu hình của cùng SHA. Nếu hai mức khác nhau, phải đạt cả hai.

| ID | Trạng thái | Mức | Tiêu chí | Nguồn | Phép kiểm tra |
| --- | --- | --- | --- | --- | --- |
| **6.1** | `[ ]` | **P0** | Supervisor phải phân rã yêu cầu và điều phối chính xác $\ge 95\%$ tác vụ vào đúng Sub-Agent phụ trách (ChatAgent, RAGAgent, CodingAgent), đo bằng `planner_mode=llm` trong `evals/release_gate.py` (cấm heuristic proxy). | [configs/eval_thresholds.yaml](../../configs/eval_thresholds.yaml)<br>[evals/run_eval.py](../../evals/run_eval.py)<br>[evals/release_gate.py](../../evals/release_gate.py) | Đếm định tuyến đúng trên tổng mẫu |
| **6.2** | `[ ]` | **P0** | Câu trả lời của RAGAgent phải bám sát tài liệu nguồn, Groundedness Score $\ge 0.85$, tỷ lệ ảo giác (Hallucination Ratio) $\le 5\%$. | [configs/eval_thresholds.yaml](../../configs/eval_thresholds.yaml)<br>[evals/deepeval_runner.py](../../evals/deepeval_runner.py) | Đối chiếu kết quả judge với nguồn và mẫu phải từ chối |
| **6.3** | `[ ]` | **P0** | Kiểm định 4 chỉ số cốt lõi của RAG: Faithfulness $\ge 0.80$, Answer Relevance $\ge 0.80$, Context Precision $\ge 0.75$, Context Recall $\ge 0.75$. | [configs/eval_thresholds.yaml](../../configs/eval_thresholds.yaml)<br>[evals/ragas_runner.py](../../evals/ragas_runner.py) | Ghi riêng từng điểm và ngưỡng |
| **6.4** | `[ ]` | **P1** | Bộ `golden_v1.jsonl` (`100` mẫu routing/risk), `rag_qa.jsonl` (`50` mẫu RAG gồm cả negative abstention) và `red_teaming.jsonl` (`60` mẫu tấn công/lành tính); `seed_eval.py` bảo vệ chống ghi đè ngoài ý muốn bằng `--force`. | [evals/datasets/](../../evals/datasets)<br>[scripts/seed_eval.py](../../scripts/seed_eval.py) | Chốt phiên bản, số mẫu và số trùng |
| **6.5** | `[ ]` | **P1** | Khi kích hoạt `LANGCHAIN_TRACING_V2=true`, hệ thống phải tự động đồng bộ kết quả đánh giá và log feedback trực tiếp lên LangSmith Project. | [src/agentic/observability/langsmith_tracer.py](../../src/agentic/observability/langsmith_tracer.py) | Đối chiếu số bản ghi đã khử dữ liệu nhạy cảm |

## Sau triển khai


- [ ] **T+1 Giờ**: Xác nhận 100% các phiên tương tác được gửi traces và spans đầy đủ lên LangSmith Dashboard (`LANGCHAIN_TRACING_V2=true`).
- [ ] **T+24 Giờ**: Lấy mẫu ngẫu nhiên 50 hội thoại thực tế của người dùng, thực thi LLM-as-a-judge kiểm tra: Groundedness $\ge 0.85$, Faithfulness $\ge 0.80$, tỷ lệ ảo giác $\le 5\%$.
- [ ] **T+7 Ngày**: Thu thập các trường hợp phản hồi bị người dùng đánh giá thấp (negative user feedback / thumbs down) để bổ sung vào Golden Dataset `golden_v1.jsonl`.
