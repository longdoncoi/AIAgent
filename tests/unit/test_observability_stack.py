"""Regression tests for the production OTel Collector, PromQL/LogQL/TraceQL,
Langfuse/LangSmith, and Grafana provisioning stack."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
OTEL_DIR = ROOT / "deploy" / "otel"
OBS_DIR = ROOT / "deploy" / "observability"
K8S_DIR = ROOT / "deploy" / "k8s"
GRAFANA_DIR = ROOT / "deploy" / "grafana"


def _load_yaml_docs(path: Path) -> list[dict[str, Any]]:
    return [doc for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")) if doc]


def _defined_agent_metrics() -> set[str]:
    """Collect every Prometheus metric name declared in src/agentic/."""
    pattern = re.compile(r'(?:Counter|Histogram|Gauge|Summary)\(\s*"(agent_[a-z0-9_]+)"')
    names: set[str] = set()
    for path in (ROOT / "src" / "agentic").rglob("*.py"):
        for match in pattern.findall(path.read_text(encoding="utf-8")):
            names.add(match)
            names.add(f"{match}_bucket")
            names.add(f"{match}_count")
            names.add(f"{match}_sum")
    return names


def test_canonical_and_deployed_otel_collector_configs_match() -> None:
    canonical = yaml.safe_load((OTEL_DIR / "otel-collector.yaml").read_text(encoding="utf-8"))
    k8s_docs = _load_yaml_docs(K8S_DIR / "otel-collector.yaml")
    cm = next(
        d
        for d in k8s_docs
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "otel-collector-config"
    )
    deployed = yaml.safe_load(cm["data"]["config.yaml"])
    assert canonical == deployed


def test_ha_and_saas_collector_configmaps_match_canonical_files() -> None:
    saas_canonical = yaml.safe_load(
        (OTEL_DIR / "otel-collector-llm-saas.yaml").read_text(encoding="utf-8")
    )
    saas_cm = _load_yaml_docs(
        ROOT / "deploy" / "overlays" / "observability-llm-saas" / "configmap-llm-saas.yaml"
    )[0]
    assert saas_canonical == yaml.safe_load(saas_cm["data"]["config.yaml"])

    gw_canonical = yaml.safe_load(
        (OTEL_DIR / "otel-collector-ha-gateway.yaml").read_text(encoding="utf-8")
    )
    gw_cm = _load_yaml_docs(
        ROOT / "deploy" / "overlays" / "production-ha" / "observability-ha-gateway-cm.yaml"
    )[0]
    assert gw_canonical == yaml.safe_load(gw_cm["data"]["config.yaml"])

    tail_canonical = yaml.safe_load(
        (OTEL_DIR / "otel-collector-ha-tail.yaml").read_text(encoding="utf-8")
    )
    tail_cm = _load_yaml_docs(
        ROOT / "deploy" / "overlays" / "production-ha" / "observability-ha-tail-cm.yaml"
    )[0]
    assert tail_canonical == yaml.safe_load(tail_cm["data"]["config.yaml"])


@pytest.mark.parametrize(
    "filename",
    [
        "otel-collector.yaml",
        "otel-collector-llm-saas.yaml",
        "otel-collector-langfuse.yaml",
        "otel-collector-ha-gateway.yaml",
        "otel-collector-ha-tail.yaml",
    ],
)
def test_otel_configs_avoid_removed_logging_exporter_and_limit_memory_first(
    filename: str,
) -> None:
    cfg = yaml.safe_load((OTEL_DIR / filename).read_text(encoding="utf-8"))
    assert "logging" not in cfg.get("exporters", {})
    for pipeline_name, pipeline in cfg["service"]["pipelines"].items():
        processors = pipeline.get("processors", [])
        assert processors and processors[0] == "memory_limiter", (
            f"{filename}: pipeline {pipeline_name} must start with memory_limiter"
        )
        assert "logging" not in pipeline.get("exporters", [])
    assert cfg["extensions"]["zpages"]["endpoint"].startswith("127.0.0.1:")
    assert cfg["extensions"]["pprof"]["endpoint"].startswith("127.0.0.1:")


def test_llm_saas_collector_redacts_and_isolates_external_exports() -> None:
    cfg = yaml.safe_load((OTEL_DIR / "otel-collector-llm-saas.yaml").read_text(encoding="utf-8"))
    assert "basicauth/langfuse" in cfg["extensions"]
    assert cfg["exporters"]["otlphttp/langfuse"]["auth"]["authenticator"] == "basicauth/langfuse"
    assert cfg["exporters"]["otlphttp/langfuse"]["headers"]["x-langfuse-ingestion-version"] == "4"
    langsmith_ep = cfg["exporters"]["otlphttp/langsmith"]["endpoint"]
    assert "/v1/traces" not in langsmith_ep, (
        "otlphttp appends /v1/traces automatically; do not double-suffix LangSmith endpoint"
    )
    assert "x-api-key" in cfg["exporters"]["otlphttp/langsmith"]["headers"]
    assert "Langsmith-Project" in cfg["exporters"]["otlphttp/langsmith"]["headers"]

    for pipe in ("traces/langfuse", "traces/langsmith"):
        procs = cfg["service"]["pipelines"][pipe]["processors"]
        assert "transform/strip_llm_io" in procs
        assert "redaction/external" in procs

    lf_cfg = yaml.safe_load((OTEL_DIR / "otel-collector-langfuse.yaml").read_text(encoding="utf-8"))
    assert "otlphttp/langsmith" not in lf_cfg["exporters"]
    assert lf_cfg["exporters"]["otlphttp/langfuse"]["auth"]["authenticator"] == "basicauth/langfuse"
    assert lf_cfg["exporters"]["otlphttp/langfuse"]["headers"]["x-langfuse-ingestion-version"] == "4"
    lf_procs = lf_cfg["service"]["pipelines"]["traces/langfuse"]["processors"]
    assert "transform/strip_llm_io" in lf_procs
    assert "redaction/external" in lf_procs


def test_loki_tempo_and_prometheus_configs_match_k8s_and_production_requirements() -> None:
    loki = yaml.safe_load((OBS_DIR / "loki.yaml").read_text(encoding="utf-8"))
    assert loki["schema_config"]["configs"][0]["store"] == "tsdb"
    assert loki["schema_config"]["configs"][0]["schema"] == "v13"
    assert loki["limits_config"]["allow_structured_metadata"] is True
    assert loki["compactor"]["retention_enabled"] is True

    loki_cm = next(
        d
        for d in _load_yaml_docs(K8S_DIR / "loki.yaml")
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "loki-config"
    )
    assert loki == yaml.safe_load(loki_cm["data"]["loki.yaml"])

    tempo = yaml.safe_load((OBS_DIR / "tempo.yaml").read_text(encoding="utf-8"))
    processors = tempo["overrides"]["defaults"]["metrics_generator"]["processors"]
    assert {"service-graphs", "span-metrics", "local-blocks"}.issubset(set(processors))

    tempo_cm = next(
        d
        for d in _load_yaml_docs(K8S_DIR / "tempo.yaml")
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "tempo-config"
    )
    assert tempo == yaml.safe_load(tempo_cm["data"]["tempo.yaml"])

    prom = yaml.safe_load((OBS_DIR / "prometheus.yaml").read_text(encoding="utf-8"))
    prom_cm = next(
        d
        for d in _load_yaml_docs(K8S_DIR / "prometheus.yaml")
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "prometheus-config"
    )
    assert prom == yaml.safe_load(prom_cm["data"]["prometheus.yaml"])


def test_grafana_provisioning_wires_all_cross_signal_correlations() -> None:
    ds_cfg = yaml.safe_load(
        (GRAFANA_DIR / "provisioning" / "datasources" / "datasources.yaml").read_text(
            encoding="utf-8"
        )
    )
    by_uid = {ds["uid"]: ds for ds in ds_cfg["datasources"]}
    assert {"prometheus-uid", "loki-uid", "tempo-uid"}.issubset(by_uid)

    prom_json = by_uid["prometheus-uid"]["jsonData"]
    assert prom_json["exemplarTraceIdDestinations"][0]["datasourceUid"] == "tempo-uid"

    loki_json = by_uid["loki-uid"]["jsonData"]
    assert loki_json["derivedFields"]
    assert all(field["datasourceUid"] == "tempo-uid" for field in loki_json["derivedFields"])

    tempo_json = by_uid["tempo-uid"]["jsonData"]
    assert tempo_json["nodeGraph"]["enabled"] is True
    assert tempo_json["serviceMap"]["datasourceUid"] == "prometheus-uid"
    assert tempo_json["tracesToLogsV2"]["datasourceUid"] == "loki-uid"
    assert tempo_json["tracesToMetrics"]["datasourceUid"] == "prometheus-uid"


def test_grafana_dashboards_reference_only_real_repo_agent_metrics() -> None:
    defined = _defined_agent_metrics()
    dashboard_files = sorted((GRAFANA_DIR / "dashboards").glob("*.json"))
    assert len(dashboard_files) == 4
    metric_ref_re = re.compile(r"\b(agent_[a-z0-9_]+)\b")

    missing: list[str] = []
    for path in dashboard_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["uid"] and data["panels"]
        for panel in data["panels"]:
            for target in panel.get("targets", []):
                expr = str(target.get("expr", ""))
                for ref in metric_ref_re.findall(expr):
                    if ref not in defined:
                        missing.append(f"{path.name}: {ref}")

    assert not missing, f"Grafana dashboards reference undefined agent metrics: {missing}"


def test_observability_images_are_digest_pinned_and_hardened() -> None:
    compose = (ROOT / "deploy" / "infra" / "docker-compose.observability.yml").read_text(
        encoding="utf-8"
    )
    compose_images = re.findall(r"^\s*image:\s*(\S+)", compose, re.MULTILINE)
    assert compose_images
    for image in compose_images:
        assert re.search(r"@sha256:[0-9a-f]{64}$", image), f"unpinned compose image: {image}"

    for manifest in ("otel-collector.yaml", "tempo.yaml", "loki.yaml", "prometheus.yaml", "alertmanager.yaml", "grafana.yaml"):
        docs = _load_yaml_docs(K8S_DIR / manifest)
        workload = next(d for d in docs if d.get("kind") in {"Deployment", "StatefulSet"})
        pod_spec = workload["spec"]["template"]["spec"]
        assert pod_spec["securityContext"]["runAsNonRoot"] is True
        assert pod_spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
        container = pod_spec["containers"][0]
        assert re.search(r"@sha256:[0-9a-f]{64}$", container["image"]), f"unpinned {manifest}"
        sc = container["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False
        assert sc["readOnlyRootFilesystem"] is True
        assert "ALL" in sc["capabilities"]["drop"]


def test_observability_secrets_and_network_policies_fail_closed() -> None:
    external_docs = _load_yaml_docs(K8S_DIR / "external-secret.yaml")
    es_names = {d["metadata"]["name"] for d in external_docs if d.get("kind") == "ExternalSecret"}
    assert {"otel-collector-secrets", "grafana-secrets"}.issubset(es_names)

    configmap_text = (K8S_DIR / "configmap-secrets.yaml").read_text(encoding="utf-8")
    for secret_key in ("LANGFUSE_SECRET_KEY", "LANGSMITH_API_KEY", "GF_SECURITY_ADMIN_PASSWORD"):
        assert secret_key not in configmap_text

    netpols = {
        d["metadata"]["name"]: d
        for d in _load_yaml_docs(K8S_DIR / "network-policy.yaml")
        if d.get("kind") == "NetworkPolicy"
    }
    assert {"allow-otel-collector", "allow-tempo-from-otel", "allow-loki", "allow-prometheus", "allow-grafana"}.issubset(netpols)
    otel_egress = netpols["allow-otel-collector"]["spec"]["egress"]
    ext_rule = next(
        rule
        for rule in otel_egress
        if any(peer.get("ipBlock", {}).get("cidr") == "0.0.0.0/0" for peer in rule.get("to", []))
    )
    excluded = set(ext_rule["to"][0]["ipBlock"]["except"])
    assert {"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.169.254/32"}.issubset(
        excluded
    )
    assert all(p["port"] == 443 for p in ext_rule["ports"])


def test_observability_configmaps_mirror_canonical_files() -> None:
    cms = {
        d["metadata"]["name"]: d
        for d in _load_yaml_docs(K8S_DIR / "observability-configmaps.yaml")
        if d.get("kind") == "ConfigMap"
    }
    assert cms["grafana-datasources"]["data"]["datasources.yaml"] == (
        GRAFANA_DIR / "provisioning" / "datasources" / "datasources.yaml"
    ).read_text(encoding="utf-8")
    assert cms["grafana-dashboards-provider"]["data"]["dashboards.yaml"] == (
        GRAFANA_DIR / "provisioning" / "dashboards" / "dashboards.yaml"
    ).read_text(encoding="utf-8")
    assert cms["prometheus-alert-rules"]["data"]["alerts.yaml"] == (
        ROOT / "deploy" / "monitoring" / "alerts.yaml"
    ).read_text(encoding="utf-8")
    for path in (GRAFANA_DIR / "dashboards").glob("*.json"):
        assert cms["grafana-dashboards"]["data"][path.name] == path.read_text(encoding="utf-8")


def test_alertmanager_config_secrets_and_least_privilege() -> None:
    canonical = yaml.safe_load(
        (ROOT / "deploy" / "monitoring" / "alertmanager.yaml").read_text(encoding="utf-8")
    )
    am_docs = _load_yaml_docs(K8S_DIR / "alertmanager.yaml")
    cm = next(
        d
        for d in am_docs
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "alertmanager-config"
    )
    assert canonical == yaml.safe_load(cm["data"]["alertmanager.yaml"])

    external_docs = _load_yaml_docs(K8S_DIR / "external-secret.yaml")
    targets = {
        d["spec"]["target"]["name"]: {item["secretKey"] for item in d["spec"].get("data", [])}
        for d in external_docs
        if d.get("kind") == "ExternalSecret"
    }
    webhook_secrets = {
        "ALERTMANAGER_WEBHOOK_TOKEN",
        "SLACK_WEBHOOK_URL",
        "TELEGRAM_BOT_TOKEN",
        "ZALO_BOT_TOKEN",
        "ZALO_OA_ACCESS_TOKEN",
        "ZALO_OA_REFRESH_TOKEN",
        "ZALO_OA_APP_SECRET",
    }
    assert webhook_secrets.issubset(targets["agentic-api-secrets"])
    assert "webhook_token" in targets["alertmanager-webhook-secret"]
    for non_api in (
        "agentic-chat-worker-secrets",
        "agentic-chat-secrets",
        "agentic-rag-secrets",
        "agentic-coding-secrets",
        "agentic-mcp-secrets",
        "agentic-temporal-secrets",
        "agentic-maintenance-secrets",
    ):
        assert targets[non_api].isdisjoint(webhook_secrets), f"{non_api} leaked webhook secret"

    configmap_text = (K8S_DIR / "configmap-secrets.yaml").read_text(encoding="utf-8")
    for secret_key in webhook_secrets:
        assert secret_key not in configmap_text

    netpols = {
        d["metadata"]["name"]: d
        for d in _load_yaml_docs(K8S_DIR / "network-policy.yaml")
        if d.get("kind") == "NetworkPolicy"
    }
    assert "allow-alertmanager" in netpols
    ingress = yaml.safe_load((K8S_DIR / "ingress.yaml").read_text(encoding="utf-8"))
    ingress_paths = [p["path"] for p in ingress["spec"]["rules"][0]["http"]["paths"]]
    assert not any("webhook" in p for p in ingress_paths)
