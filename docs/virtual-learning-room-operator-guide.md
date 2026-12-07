# brain.link Nano — Virtual Learning Room, VampShell, Guardian & CLI Dashboards Guide

## 1. Architecture Summary

The Virtual Learning Room extends `brain.link Nano` with a contained, CPU-first programming practice and evaluation environment coordinated by **SimCore**, supervised externally by **Guardian**, and isolated directly by **VampShell** with **zero Docker, zero external apps, and 0 MB idle RAM**:

- **VampShell (`backend/vampshell/`) — Zero-Daemon OpenShell-Compatible Kernel Sandbox**:
  - **Why VampShell**: Upstream NVIDIA OpenShell (`NVIDIA/OpenShell`) introduces a clean `version: 1` declarative YAML policy model, Cedar-based formal policy verification, credential brokering, and OCSF v1.8.0 security telemetry, but on Windows it requires **Docker Desktop + WSL2** (`vmmemWSL` consuming gigabytes of background RAM). **VampShell** implements OpenShell's declarative `version: 1` YAML schema (`filesystem_policy`, `landlock`, `process`, `network_policies`, `credential_providers`), Cedar-style formal safety prover (`forbid` strictly overrides `permit`), OCSF v1.8.0 hash-chained telemetry, and CLI (`vampshell policy`, `vampshell sandbox`, `vampshell logs`), backed by a **native zero-daemon Windows NT Kernel driver (`Win32AppContainerKernelDriver`)** (with `PosixLandlockRlimitDriver` fallback on Linux/POSIX).
- **Independent Execution & Grading (`backend/cpe/execution_grading.py`)**:
  - `ExecutionState`: `queued`, `running`, `finished`, `error`, `timed_out`, `blocked`, `cancelled`.
  - `EvaluationState`: `ungraded`, `passed`, `failed`, `unavailable`, `error`.
  - Ungraded executions earn `0.0` correctness reward (`verified=False`) and cannot promote skills or lessons.
  - `AttemptVerdictLedger` enforces one HMAC-capability-sealed `AuthoritativeVerdict` per `attempt_id` bound to the exact SHA-256 `candidate_digest`, and at most one idempotent learning update per accepted verdict:
    - Conflicting second verdict → `rejected_conflicting_verdict` (conflict logged, original verdict kept).
    - Replayed/duplicate verdict → `ignored_duplicate_verdict` (`0.0` extra reward, no second learning update).
    - Late result after cancellation → `rejected_late_after_cancel` (remains `cancelled` / `ungraded`).
    - Mismatched candidate bytes → `rejected_stale_digest`.
    - Grader exception or transport loss → `error` / `unavailable` (`0.0` correctness reward).
    - Legacy records lacking provenance → marked `ungraded_legacy` and excluded from promotion.
- **SimCore & MicroWorld (`backend/simcore/`)**:
  - Single-room offline Python is the workstation default (`max_active_rooms=1`).
  - Bounded multi-room scheduling supports concurrent Python rooms and polyglot rooms (**World A / Python**, **World B / Rust**, **World C / JavaScript**).
  - `RoomWorkspace` confines scratch edits to an explicit relative file allowlist and byte cap (`16 KiB` default), requiring `expected_version` / `expected_sha256` preconditions so stale or invalid edits leave the prior file intact.
  - `CPECodeAuthor` (`author="brain.link_cpe"`) uses `CognitiveProcessingEngine` to select and revise structural AST/token repair patches and pure combinator synthesis programs from sanitized public test diagnostics and recalled `VerifiedLesson`s. `SimpleScriptedBaseline` (`author="scripted_baseline"`, `provenance="scripted_fixture"`) is strictly separated from native capability claims.
  - `IndependentEvaluator` holds hidden test suites on the host outside all rooms and sandboxes, evaluates candidates over a bounded typed I/O vector protocol (`eval-protocol-v1.0`) without importing guest code on the host or sending expected values into the guest, and enforces a per-run hidden submission budget (`max_hidden_submissions=2`).
  - `SharedKnowledgeCoordinator` issues immutable versioned read-only snapshots (`SharedKnowledgeSnapshot`) to rooms, rejects raw source/executables, deduplicates compact operator lessons, and requires target-language verification before counting cross-language transfer.

---

## 2. Zero-Daemon Windows NT Kernel Isolation (`VampShell`)

Every room compilation/test job and every default CPE `sandbox_code` job runs inside a disposable **VampShell** kernel sandbox (`Win32AppContainerKernelDriver`) directly on Windows 10/11 (`ntoskrnl.exe` via `kernel32`, `advapi32`, and `userenv`)—requiring **no Docker Desktop, no WSL2 VM, no background service, and no Administrator privileges**:

```powershell
.\.venv\Scripts\vampshell.exe status
.\.venv\Scripts\python.exe -m backend.main guardian status
```

Guardian verifies the live VampShell runtime & host toolchain SHA-256 digest (`pinned_image_id` in `data/guardian/policy.json`) and Windows NT kernel `AppContainer` + `JobObject` support prior to admitting any job. If kernel isolation fails, the runtime digest mismatches, policy/OCSF/audit verification fails, or the supervisor heartbeat expires, Guardian **fails closed** (`execution_state="blocked"`).

### Per-Job & Host Limit Enforcement Matrix

| Limit / Boundary | VampShell Native Kernel Mechanism | Enforcement Check (`tests/test_guardian_containment.py` & `tests/test_vampshell.py`) |
| --- | --- | --- |
| Network (default-deny) | `CreateAppContainerProfile` with `CapabilityCount = 0` → **Windows Filtering Platform (WFP)** kernel drop | Outbound TCP to `1.1.1.1:53`, `127.0.0.1:8000`, `localhost:80` blocked by kernel (`PermissionError` / `WSAEACCES 10013`) |
| Host FS & Peer Sandboxes | Unique per-sandbox AppContainer SID (`S-1-15-2-...`) + protected SDDL NTFS DACL (`D:P`) | Reading repo `README.md`, `policy.json`, or peer sandbox `scratch/` raises `PermissionError`; writing `readonly/` or `C:\Windows` raises `PermissionError` |
| Unprivileged identity | Kernel AppContainer token (`TokenIsAppContainer == 1`, `IsUserAnAdmin() == 0`) + `JOB_OBJECT_UILIMIT_ALL` | Verified via `GetTokenInformation(TokenIsAppContainer)` inside guest; scrubbed Unicode env (`CREATE_UNICODE_ENVIRONMENT`) |
| Real-time deadline | Host `time.monotonic()` watchdog + `TerminateJobObject` | Infinite loop killed at `wall_seconds` → `execution_state="timed_out"` |
| CPU quota | `JobObjectCpuRateControlInformation` (`JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP`) + `JOB_OBJECT_LIMIT_JOB_TIME` | Spin loop hits CPU/wall ceiling → `timed_out` |
| Memory ceiling | `JOB_OBJECT_LIMIT_PROCESS_MEMORY` + `JOB_OBJECT_LIMIT_JOB_MEMORY` | 96 MiB allocation under 40 MiB cap triggers immediate `MemoryError` (`memory_oom`) |
| Process / spawn limit | `JOB_OBJECT_LIMIT_ACTIVE_PROCESS` (`ActiveProcessLimit`) + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` | Child process loop under `pids_limit=5` fails with `OSError` (`WinError 1816: Not enough quota`) |
| Disk / file size | Read-only `sitecustomize.py` quota wrapper + host `scratch/` byte watchdog | 512 KiB write under 128 KiB cap raises `OSError(EFBIG)` / `limit_breach="disk_bytes"` |
| Open FDs & Output I/O | `sys.addaudithook` open-file counter (`EMFILE`) + host stdout/stderr pipe byte cap | Opening 64 files under cap 24 fails (`EMFILE`); 200 KiB stdout flood killed (`output_bytes`) |
| Host queue & concurrency | Atomic job leases in `state.json` (`max_concurrent_jobs`, `max_queued_jobs`) | Excess concurrent submissions return `execution_state="blocked"`, `limit_breach="queue_capacity"` |

---

## 3. CLI Reference & Operator Procedures

### VampShell CLI (OpenShell-Compatible, Zero Daemon)

```powershell
# Inspect kernel driver, 0 MB idle RAM status, SHA-256 pinned toolchains, and OCSF chain
.\.venv\Scripts\vampshell.exe status

# Validate a declarative version: 1 YAML policy offline with the Cedar-style safety prover
.\.venv\Scripts\vampshell.exe policy lint policy.yaml

# Create, execute in, dynamically update policy on, audit OCSF denials, and destroy a sandbox
.\.venv\Scripts\vampshell.exe sandbox create --name demo
.\.venv\Scripts\vampshell.exe sandbox exec demo -- python -c "print(6 * 7)"
.\.venv\Scripts\vampshell.exe policy update demo --rule-name py_docs --binary python --add-endpoint docs.python.org:443:read-only:https:enforce
.\.venv\Scripts\vampshell.exe logs demo --denials-only
.\.venv\Scripts\vampshell.exe sandbox destroy demo
```

### Room, Guardian & Terminal Dashboard CLI Entry Points

```powershell
# 1. Virtual Learning Room Simulation dashboard (default terminal view; works idle or with --run-id)
.\.venv\Scripts\python.exe -m backend.main terminal --view simulation --run-id <run-id>

# 2. Companion Mind, Body, and Coupled Body x Mind Analyzers (attach concurrently to any room run)
.\.venv\Scripts\brain-mind.exe --run-id <run-id>
.\.venv\Scripts\brain-body.exe --run-id <run-id>
.\.venv\Scripts\brain-bodymind.exe --run-id <run-id>

# 3. Start a single-room offline Python session (30 virtual days)
.\.venv\Scripts\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30

# 4. Start a detached background room (or add --forever for continuous workstation study)
.\.venv\Scripts\python.exe -m backend.main room start --lesson python-repair --seed 101 --virtual-days 30 --detach --run-id run-demo-101

# 5. Run and inspect the multi-file Workstation Full-Stack Web Chat challenge
.\.venv\Scripts\python.exe -m unittest tests/test_web_chat_app_build.py -v
.\.venv\Scripts\python.exe -m backend.main room start --lesson web-chat-app --seed 101 --virtual-days 7 --run-id run-webchat-101
.\.venv\Scripts\python.exe -m backend.main terminal --view simulation --run-id run-webchat-101
.\.venv\Scripts\python.exe -m backend.main room serve-app --run-id run-webchat-101 --port 8090

# 6. Machine-readable room & Guardian status
.\.venv\Scripts\python.exe -m backend.main room status --run-id <run-id> --json
.\.venv\Scripts\python.exe -m backend.main guardian status

# 7. Stop one room or trigger latched Emergency Stop All (works even if UI/room is closed or hung)
.\.venv\Scripts\python.exe -m backend.main guardian stop --room <run-id> --reason "operator halt"
.\.venv\Scripts\python.exe -m backend.main guardian stop --all --reason "emergency halt"

# 8. Reproducible end-to-end verification, multi-seed comparison & terminal capture generator
.\.venv\Scripts\python.exe -m scripts.vlr_demo --output docs\vlr-experiment-report.json
```

### Operator Emergency-Stop Rearm Procedure

When `guardian stop --all` (or `!` / `F12` in the Simulation dashboard) is triggered:
1. Guardian atomically sets `emergency_stop=true` in `data/guardian/state.json` (latched across controller and machine restarts), halts all new room and CPE sandbox admissions, terminates active VampShell sandbox process trees (verified by PID + creation timestamp), deletes ephemeral AppContainer profiles, and quarantines interrupted job metadata under `data/guardian/quarantine/`.
2. Inspect status, audit trail, and reconciled state:
   ```powershell
   .\.venv\Scripts\python.exe -m backend.main guardian status --json
   .\.venv\Scripts\python.exe -m backend.main guardian reconcile
   ```
3. Explicitly rearm Guardian once ready:
   ```powershell
   .\.venv\Scripts\python.exe -m backend.main guardian rearm --reason "verified clean sandbox state"
   ```
4. Interrupted rooms remain marked `stopped` (`requires_fresh_launch=true`) and never auto-resume; start a fresh run with `room start`.

### Admin Documentation Importer (Disabled by Default)

```powershell
.\.venv\Scripts\python.exe -m backend.main guardian docs status
.\.venv\Scripts\python.exe -m backend.main guardian docs enable --reason "approve python stdtypes sync"
.\.venv\Scripts\python.exe -m backend.main guardian docs import --resource-id python-builtin-functions
.\.venv\Scripts\python.exe -m backend.main guardian docs disable --reason "return to offline default"
```

---

## 4. Dashboard Key Bindings

### Simulation Dashboard (`terminal --view simulation`, default)

| Key | Action |
| --- | --- |
| `w` / `Tab` | Cycle selected room run (`World A / Python`, `World B / Rust`, `World C / JavaScript`) |
| `1` – `7` or `[` / `]` | Switch SimCore detail panel (`Virtual Clock`, `Learning Engine`, `Code Laboratory`, `Problem Solving`, `Memory System`, `Evaluation Engine`, `Desk & Workstation PC`) |
| `f` | Cycle timeline filter (`ALL`, `CPE`, `DIFF`, `TESTS`, `EVAL`, `MEMORY`, `GUARDIAN`, `CLOCK`) |
| `Up` / `Down` (`k` / `j`) | Scroll timeline events or source/diff view |
| `i` | Toggle bounded active source, unified diff, and provenance inspector |
| `p` | Pause / resume admitting room actions (identifies any running attempt) |
| `Space` / `.` | Step 1 room stage while paused |
| `x` | Stop selected room via Guardian (`stop_room`) |
| `!` / `F12` | Trigger latched Guardian **Emergency Stop All** (`emergency_stop_all`) |
| `?` / `Esc` | Toggle help overlay / return to main dashboard |
| `q` | Close read-only viewer (saves viewer trace cursor; leaves active background run under Guardian supervision) |

### Companion Mind, Body & Coupled Body×Mind Analyzers (`brain-mind`, `brain-body`, `brain-bodymind`)

- **`brain-mind` (`terminal --view mind`)**: `1`–`5` or `[` / `]` switches across CPE 14-subsystem activations, `NeuralFabric` diagnostics, memory stores, code learning stats, and timeline; `w` / `Tab` switches runs; `q` quits.
- **`brain-body` (`terminal --view body`)**: `Up` / `Down` or `[` / `]` navigates 28+ anatomical regions; `o` or `F1`–`F10` selects physiological overlays (`anatomy`, `neural`, `pain`, `perfusion`, `temperature`, `hormones`, `stress`, `injury`, `inflammation`, `reproductive`); `s` toggles peripheral-to-thalamic signal queue; `w` / `Tab` switches runs; `q` quits.
- **`brain-bodymind` (`terminal --view bodymind`)**: Displays side-by-side somatic vitals/hormones, live cognitive modifiers (`working_memory_capacity`, `attention_stability`, `reward_sensitivity`), recent `RoomEmbodimentBridge` coupling events, and sparkline series; `o` cycles body overlays; `w` / `Tab` switches runs; `q` quits.
