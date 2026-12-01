# RM27 Sim component instructions

Current research prose uses 接觸試驗台 (contact-test structure), 接觸判定模組
(contact-evaluation module), and 目標接觸板 (target contact plate) for the older
"base", "hit module", and "armor plate" names. Preserve original asset names,
API identifiers, source attribution and frozen evidence. Simulation contact
scoring does not establish the presence of a physical sensing module.

## Component ownership (2026-11-13)

Aircraft models, fields, props, collision geometry, mass/inertia metadata and
scene asset selection are maintained through `components/rm27_sim/`. Non-RL
and RL consume shared Sim interfaces and asset configuration; do not maintain
independent current-model or field copies in those consumers. Registered external
MJCF repositories remain asset dependencies; preserve frozen evidence and baselines.

This checkout is `components/rm27_sim`, the shared native simulator, physics,
scene, sensor-generation and replay component. Traditional ASM2 planning,
guidance, M3 estimation and recovery research live in `../rm27_non_rl`; its
active plan is `.agents/plans/plan_asm2_autonomous_handover_01.md` there.
Shared native APIs must not import Non-RL or RL. Legacy explicit experiment/M3
entries forward to Non-RL only when called. Preserve the old `rm_uav_mujoco`
directory alias for frozen evidence and unchanged RL consumers. Prior task
plans and evidence below remain historical; active Non-RL progress is recorded
only in the Non-RL plan §0.

## Project work entry

Use [engineering.md](.agents/docs/engineering.md) for the shared engineering
method. Before changing behavior, read the relevant
[SPEC](.agents/docs/SPEC.md) requirements and acceptance criteria; use
[DESIGN](.agents/docs/DESIGN.md) for ownership and interfaces, and
[ROADMAP](.agents/docs/ROADMAP.md) for milestones and dependencies.
Follow the shared workflow: 理解 → 規劃 → 實作 → 驗證 → 記錄 → 發布.
The user owns direction and learning pace; discussion and attachments are inputs,
not execution instructions. Match the requested learning/planning/implementation
mode and verify advice against local code and evidence before adopting it.
Keep one local activity plan per work item: use `.agents/plans/PLAN.md` for new
work without an existing plan; continue explicitly named plans at their original
paths. Resume from §0; never duplicate progress or overwrite another active task.
Small edits need no plan. Keep reusable knowledge in `docs/notes/` or the existing
notes location; `.agents/` tracks only `docs/`. Deliver verified changes first;
commit/push/merge/deployment require explicit authorization for that action.

Implementation stays in `rm27_sim/` and `packages/physics/`, with checks
in `tests/`.

## RK3576 reference documents

For hardware or deployment work in the RM27 parent checkout, first read
`../../docs/REAL_HARDWARE.md`, section "RK3576 vendor references (DDR5 only)";
raw manuals are in `../../RK3576/`. Use only LPDDR5 CV00 / MV12 references,
not LPDDR4 variants. These local manuals are not bundled with standalone clones;
if absent, report the missing references and do not guess board-specific values.
The selected documents do not establish the installed revision or hardware qualification.

## PDF-aligned current scope (2026-10-30)

Research source: `RM27 无人机组开发文档 (2).pdf`, SHA-256
`d4526f85248623ada0a7c64e120184c8b6838dae215593ea034ee6e8825c437e`.
The current research goal is for a UAV to identify a fixed target contact plate
through vision, then make controlled contact with a designated underside pad at a
prescribed attitude relative to the plate. The mission includes separation,
recovery of stable flight and state estimation, and visual reacquisition for
repeated contact in one sortie.
As of 2026-11-11, RK3576 is the sole active RM27 onboard platform.
M3C is retired from development and deployment; its source, data, and validation
records remain historical references. Platform acceptance requires RK3576 evidence.
Return-to-dock and precision landing below belong to historical baselines, not the
new season's mandatory deliverables. Traditional/RL allocation remains a research
choice. Detailed algorithms/hardware tasks are scheduled separately by the user.

Component responsibility: Shared Physics, scene composition, synthetic sensing,
continuous native execution, engineering scoring and replay. Existing local,
full-field and PX4 SITL results retain their distinct model/sensor profiles.
The 2026-10-30 interface batch exercised synthetic VehicleEstimate and CTBR
proxy reception only; its offline scope does not supersede later authorized
research. Each task requires its own explicit execution and publication scope.

## Common engineering standard

Apply `.agents/docs/engineering.md` for the shared engineering process. This
file is the local adapter for the independent simulation workspace.

## ASM2 research entry

Read `.agents/docs/SPEC.md`, `.agents/docs/DESIGN.md` and `.agents/docs/ROADMAP.md`.
Use `../rm27_non_rl/.agents/plans/plan_asm2_autonomous_handover_01.md` §0 for
current N1 autonomous handover work, continuing the R3 history. Its current
registration ledgers govern the remaining trial budget. Integrated R3/R2.2-B history remains in
`.agents/plans/plan_asm2_r22b_non_gt_estimation_01.md`. The user authorized bounded
sensor-driven native trials with commands; this does not authorize hardware or publication.
R2.2 history remains in `.agents/plans/plan_asm2_r22_state_integrity_01.md` §0.
R2.1 history remains in `.agents/plans/plan_asm2_r21_impact_observability_01.md` §0.
R1/R2 history remains in `.agents/plans/plan_asm2_r1_robust_contact_recovery_01.md` §0.
Prior impact-recovery evidence remains in `.agents/plans/plan_impact_recovery_01.md`.
Non-RL runtime sources and task tests live in `../rm27_non_rl/`; shared simulation
sources remain in `rm27_sim/`, with shared checks in `tests/`.

## Shared physics ownership

`packages/physics` owns the reusable `rm27-contact-physics` package. It accepts explicit
configuration and must not import RL, Gymnasium, Torch, or parent workspace code.
RL owns training environments, rewards and policy evaluation orchestration.
`rm27_sim/` owns simulation scene composition, mission execution, SITL adapters
and recorded-state viewers. Parent `rm27/` retains compatibility entry points
and non-simulation cross-component work. Preserve existing M0–M3 and G1 behavior;
package relocation does not qualify a new flight or change those implementations.

## Component boundaries

- Preserve the separate MuJoCo simulator and Pygame controller processes and
their UDP protocol. Do not silently add keyboard callbacks to the viewer or
make the viewer an actuator.
- Keep M0-M3 benchmark contracts and their measured-state/truth separation.
A benchmark result is a software or simulation result; it is not a sensor,
flight-controller or real-aircraft qualification.
- Record MuJoCo/model versions, configuration and random seeds for comparable
runs. Classify headless and live-view runs separately and use bounded output
folders for generated reports.
- Simulation-only SITL adapters are owned here. Firmware source/builds, raw CAD,
field/MJCF assets and historical recordings are external inputs registered with
`python -m rm27_sim configure-assets`. Never import parent or RL implementation
from rm27_sim. Keep hardware operations and credentials outside this workflow.

## Verification

Use the repository environment and run `python -m pytest -q` plus the affected
M0-M3 benchmark when changing simulator, controller, protocol or estimator
behavior. Do not claim M4 or sim-to-real performance from the existing M0-M3
checks alone.

## Simulation workspace entry

Read README.md for setup and commands. `rm27_sim/` owns runtime code, `configs/`
owns reviewed simulation settings, and ignored `artifacts/` owns new results.
`.local/assets.json` is a machine-local path registry; it is not a portable
requirement or a source asset. A separate clone must configure its own asset paths.
The older root import/CLI adapters and config symlinks exist for historical
consumers; do not add a second implementation there. Remove adapters only after
the associated root consumers, tests and documented commands have migrated.
Preserve model hashes and recorded-state behavior during this migration.


## Shared real-camera test videos

Read `data/shared_vision/README.md` and its linked manifest before using the
shared real-camera MP4 fixtures. This local relative link points to the RM27
integration workspace's `data/vision/` catalog; raw videos are not bundled in
Git clones. Keep inputs unchanged and derived results in this repo's ignored
artifacts. Encoded video alone is not synchronized Camera+IMU VIO or verified
sensor/exposure timing evidence. If the link/data is absent, obtain or relink
the shared dataset instead of inventing missing provenance.

## Shared M3C and MaixCAM2 board references

For M3C/MaixCAM2 carrier, wiring or mechanical reference work, read
`data/shared_m3c_board/README.md` and `data/shared_m3c_board/manifest.json`;
source files are under `data/shared_m3c_board/raw/`. This relative local link
resolves to the integration repo's single hardware reference collection. Match
378C/379C/3.0 documents to the actual board; filenames do not verify installed
revision, IMU wiring or camera synchronization. Keep sources unchanged and
derivatives in this repo's artifacts. Standalone clones need the payloads and a
new local link; report missing data.
