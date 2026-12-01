# Alias lab: what does a running API serve when the alias moves?

Reproduce: `bash scripts/seed_registry.sh` (once), then `bash labs/alias_lab.sh`.

Real output:

```
ai4i-failure@champion -> v1
--- start API with MODEL_URI=models:/ai4i-failure@champion
GET /health -> {"status":"ok","model_version":"1"}
--- move alias while the process runs
ai4i-failure@champion -> v2
GET /health -> {"status":"ok","model_version":"1"}
--- restart
GET /health -> {"status":"ok","model_version":"2"}
--- restore
ai4i-failure@champion -> v1
```

## Result: deploy a frozen version number

The API resolves the alias to a version number once, at startup, and keeps serving that
model. Moving `champion` changes nothing for running processes. It only takes effect on the
next restart, which makes the served version depend on when each replica started.

So we deploy a frozen version number, never an alias. `scripts/export_model.py N` copies
version N out of the registry, the image `ai4i-api:vN` embeds it, and the version reported
by `/health` and `/predict` comes from the exported metadata. An image tag then says exactly
what it serves, and a rollback is a different tag.
