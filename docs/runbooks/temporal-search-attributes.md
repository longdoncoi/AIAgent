# Temporal visibility search attributes

The worker writes typed visibility attributes for every durable execution:
`TenantId` and `OwnerId` are required; `ThreadId` is optional. These fields
must exist in the target Temporal namespace before the API or worker is
promoted. The SDK does not create namespace metadata implicitly.

Run the following once per namespace with a Temporal CLI that is authenticated
to the production Temporal frontend (replace the namespace and address for the
environment):

```powershell
$env:TEMPORAL_ADDRESS = "temporal-frontend:7233"
$namespace = "agentic-production"

temporal operator search-attribute create --address $env:TEMPORAL_ADDRESS --namespace $namespace --name TenantId --type Keyword
temporal operator search-attribute create --address $env:TEMPORAL_ADDRESS --namespace $namespace --name OwnerId --type Keyword
temporal operator search-attribute create --address $env:TEMPORAL_ADDRESS --namespace $namespace --name ThreadId --type Keyword
temporal operator search-attribute list --address $env:TEMPORAL_ADDRESS --namespace $namespace
```

The create commands are idempotent in the deployment runbook: if a field
already exists, verify that its type is `Keyword` and continue. A type mismatch
is a release blocker because the typed SDK payload would be rejected. Argo CD
promotion should run this check before syncing the API, worker, and workflow
deployments. The application code is in
`src/agentic/workflows/client.py::temporal_search_attributes` and is shared by
the dispatch and admin control-plane paths.
