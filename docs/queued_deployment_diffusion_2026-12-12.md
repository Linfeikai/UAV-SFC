# Deployment diffusion local pilot, 2026-12-12

## Question and frozen setting

Can a conditional diffusion actor learn whole task placement from the successful tree teacher, while keeping the exact `small_queued_sfc_v1` / `queue_cpu1_bw2` scene and track6 flight fixed? This is an offline deployment actor experiment, not joint DiffusionSAC or learned flight. Prior successful tree evidence and failed joint runs remain closed.

Scene: two UAVs, eight stationary hotspot UEs, CPU1GHz per UAV, bandwidth parameter2MHz, M8/K2, max four VNFs/chain, 40 slots, Poisson arrival mean0.25 per UE/slot, existing queue/deadline/reward/physics. Use `load_protocol()` plus explicit overrides; no generic defaults.

## Mechanism and boundaries

- Reuse the existing `_EpsilonNet` and cosine schedule for eight-dimensional whole-plan DDIM (8 reverse steps, x0 prediction). Decode an entire placement jointly; keep track6 flight fixed.
- The 264-dimensional observed context includes raw scene/context plus public R0 action load/geometry descriptors. Training-only normalization is saved in the checkpoint.
- At inference there is no teacher/reward scoring or simulator call. Generate a joint eight-VNF mapping and project by Euclidean distance onto capacity-decoded legal actions. Enumeration is action decoding, not candidate-outcome execution.
- This bounded prototype supports the frozen two-UAV/eight-VNF scene. No scalability or SAC claim.

## Data and predeclared decision

Reuse only original training labels from tree training groups42/43/44, not their weights as student weights. Tree42 checkpoint SHA256 is pinned. New64 teacher rollouts use seeds780000-780063. These generate demonstrations with zero new counterfactual branches. Existing original-reward training labels replace a teacher action only when it loses more than0.2 immediate reward to the labeled best action.

Holdout: previous three training-only episode holdouts. Select among500/1500/3000/6000 updates by lowest original-reward regret. These holdouts never train student parameters or normalization.

Fresh validation781000-781019: frozen selected student, separately named teacher diagnostic, and all18 registered rules on identical arrivals. Teacher never runs inside student inference. Only if completion >= strongest rule+0.5pp, observed crash<=5%, and reward>=that rule, proceed to50 fresh confirmation episodes782000-782049. Otherwise stop this pilot and preserve failure; no extra training based on validation results. Confirmation seeds remain unused if validation fails. No final-test or independent-replica success claim from this pilot.

Smoke uses separate seeds779700 and779800-779801, two updates; smoke is solely a pipeline check. Sixteen deployment/model/environment tests passed before the official run. Runtime source snapshots and hashes preserve the actual scientific code. Local CPU only, no server or automation activity.
