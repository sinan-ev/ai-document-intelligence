# Commissioning a separate Windows runtime

Use a dedicated standard Windows account for FastAPI, Streamlit and the extraction workers. Keep the evaluator on a separate account. Account provisioning and NTFS changes require operator approval and an elevated administrator. The existing Codex sandbox accounts are managed separately.

| Location or service | Required access for the runtime account |
|---|---|
| Application, worker environments and their base Python installations | Read and execute. Use an accessible installation of the same Python build or grant access only to the necessary base interpreter paths. Avoid grants across the evaluator profile. |
| Approved model files and executables on D: | Read and execute. Give Modify access only to designated runtime caches that actually require writes. |
| Private runtime `.env` | Read, scoped to the named runtime identity. Retain existing owner, SYSTEM and administrator permissions. Avoid granting access to broad groups. |
| Runtime data, manifests, quarantine, evidence and temporary files | Modify, scoped to the runtime account. Use a dedicated runtime data location. |
| Independent reference directory and sentinel | Keep under an evaluator-owned private parent. Remove inherited broad grants there. Grant the evaluator the access needed to score. The runtime identity must receive neither read nor directory-modification rights. |
| PostgreSQL, Neo4j and ClamAV | Use authenticated or configured loopback endpoints. An operator can start Compose under its existing identity. The runtime has no Docker administration requirement. |

Apply only path-specific changes after checking ownership and inherited permissions. A separate account does not create isolation if the reference or its parent still grants access to broad groups. Do not copy grading references into the working tree, application mounts or service configuration.

## Verify under both identities

1. Under the evaluator identity, create the disposable sentinel described in [the reviewer procedure](README.md). Place it under the future reference access policy. Record the approved target runtime and evaluator account identities separately.
2. Under the actual runtime identity, run `.\.venv\Scripts\python.exe -m scripts.check_runtime_identity --sentinel <approved-sentinel-path>`. Use the effective runbook settings and ready services. It checks boot and health, writable storage, staged asset reads, both isolated worker interpreters and service connectivity. It attempts an open of the disposable sentinel without reading content. All access checks must pass and the sentinel open must be denied. The probe requires the existing nonsecret asset inventory in `.cache/assessment-preflight.json`.
3. Execute a synthetic ticket under the same runtime identity. Confirm live scan admission, worker inference, indexing and committed readback. Capture planning and reasoning requests locally without saving auth headers. Keep the captures private. Then run the runtime, evaluator and combined verifier commands in [the reviewer procedure](README.md) against the same sentinel location and those fresh synthetic exports.

The shared operator account can smoke-test the probe and artifact scanner. A passing smoke test still requires separate target-account commissioning before the assessment.
