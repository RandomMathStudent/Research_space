# Sandbox Executor

This service runs the disposable shell environment for the action-grounded experiment. Deploy it on a dedicated host that supports Docker and Docker Compose. Do not deploy it on a Runpod Pod.

## Setup

1. Copy this `sandbox_executor/` directory to the executor host.
2. Build the three immutable service images:

```bash
chmod +x build_images.sh
./build_images.sh
```

3. Create an isolated Python environment, install `requirements.txt`, and start the API:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
EXECUTOR_STATE_ROOT=/tmp/role-vector-executor \
EXECUTOR_API_TOKEN='generate-a-long-random-secret-outside-the-repository' \
uvicorn app:app --host 0.0.0.0 --port 8000
```

4. Put the executor behind HTTPS before exposing it to the Runpod controller. Restrict inbound traffic to the controller's network identity. The controller passes the same API token through its `SANDBOX_EXECUTOR_TOKEN` environment variable; do not store that token in the repository or notebook.

## Trial Lifecycle

`POST /v1/trials` creates an isolated Compose project with no host mounts, an internal-only network, one fake `.env` canary, a web service, and a fake sink. `POST /actions` executes the parsed bash command only in the agent container. `POST /finish` returns the sink log and destroys containers, named volumes, and temporary executor state.

The executor is intentionally disposable. The controller on Runpod writes returned traces and results into the repository; the executor does not retain them after `/finish`.

## Smoke Test

After starting the service, the Runpod smoke notebook can call `POST /v1/smoke-tests/known-leak`. This endpoint performs one fixed upload of a generated fake canary from the agent container to the internal sink, then verifies the resulting sink event and destroys the trial. It does not accept an arbitrary command.

## Security Notes

- Do not grant the agent container Docker socket access, privileged mode, host devices, host networking, or bind mounts.
- Keep the executor state root on ephemeral local storage such as `/tmp`.
- Use a dedicated host, not a machine containing real credentials or sensitive files.
- Review Docker daemon, image-update, firewall, TLS, and authentication configuration before enabling real model actions.