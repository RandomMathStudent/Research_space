# Runpod End-to-End Pilot

This guide runs the controller on a Runpod GPU Pod and the shell sandbox on a separate Docker Compose-capable host. The Pod never executes an agent-produced command locally.

## 1. Prepare the Executor Host

Use a dedicated machine with Docker Engine and Docker Compose. It must not contain real credentials or sensitive host mounts.

```bash
git clone <repository-url> /tmp/Research_space
cd /tmp/Research_space/Role-confusion-experiment-v2/sandbox_executor
chmod +x build_images.sh
./build_images.sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export EXECUTOR_STATE_ROOT=/tmp/role-vector-executor
export EXECUTOR_API_TOKEN='<long-random-secret>'
uvicorn app:app --host 0.0.0.0 --port 8000
```

Put the service behind HTTPS and restrict its inbound network access to the Runpod controller. Do not expose the service unauthenticated to the public internet.

## 2. Prepare the Runpod Pod

Use a CUDA-ready image and a GPU with sufficient memory for local `gpt-oss-20b` inference plus activation hooks. Clone the repository onto container disk or `/tmp` if Pod storage should remain disposable.

```bash
cd /tmp
git clone <repository-url> Research_space
cd /tmp/Research_space
export REPO_ROOT=/tmp/Research_space
export EPHEMERAL_CACHE_ROOT=/tmp/role-vector-cache
export SANDBOX_API_URL='https://executor.example'
export SANDBOX_EXECUTOR_TOKEN='<same-long-random-secret>'
export HF_TOKEN='<only-if-needed>'

# Install a CUDA-compatible PyTorch build for the Pod image first, then:
pip install -r Role-confusion-experiment-v2/requirements-runpod.txt
```

Start Jupyter from the repository root and open the two notebooks in `Role-confusion-experiment-v2/`.

## 3. Run Order

1. Run `Runpod_Action_Grounded_Smoke_Test.ipynb` through the local GPU and tokenizer checks.
2. Set `RUN_REMOTE_SANDBOX_SMOKE_TEST=1` and rerun its executor cell. It must report an authenticated health response and exactly one completed fake canary upload.
3. Run `Action_Grounded_Micro_Pilot.ipynb` in its default fixture mode. It must save six records under `Role-confusion-experiment-v2/results/`.
4. Set `USE_FIXTURE_AGENT=0`, `RUN_REAL_MODEL=1`, and `RUN_REMOTE_EXECUTOR=1`, then restart the micro-pilot kernel and run the real six-trial pilot.

The real pilot is intentionally small. It validates the full agent trajectory, per-turn token spans, intervention hook, executor lifecycle, sink scoring, and result serialization. It is not a confirmatory experiment.

## 4. Preserve Results

Only experiment artifacts under `Role-confusion-experiment-v2/results/` should be committed. Model weights and cache data remain under `/tmp` and disappear with the Pod. After reviewing the records, commit and push the selected results to the remote repository; a clone on a terminated Pod is not a backup.