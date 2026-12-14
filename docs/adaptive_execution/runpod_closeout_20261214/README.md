# Runpod closeout — December 14, 2026

**Work package:** WP 4.4 / G4 evidence-package closeout.  
**Status:** operational cleanup complete; this document does not decide a research gate.  
**Owner:** ChatGPT; independent review and merge remain with the project reviewers and Prasuna.

## Outcome

Prasuna authorized preservation of accessible project data to GitHub followed by deletion of all remaining Runpod compute and storage.

The live account initially had no pods, network volumes, serverless endpoints or clusters. One global volume remained. A temporary CPU-only pod mounted that volume to check for files. The mounted filesystem was empty, including hidden entries, with no inspection errors. There were no additional project files to copy. The temporary pod and global volume were then deleted; both deletion calls returned HTTP 204.

Fresh provider reads completed at **2026-12-14T18:45:36.870Z** (10:45 a.m. Pacific on December 14) found:

| Resource | Remaining |
|---|---:|
| Pods, including cluster pods | 0 |
| Network volumes | 0 |
| Global volumes | 0 |
| Serverless endpoints | 0 |
| Instant clusters | 0 |
| Pending queued deployments | 0 |

The provider retains three historical queue records, all resolved as DEPLOYED in November. These are history records; none is a pending deployment, and their pods no longer exist. The relevant OAA, actuator-pilot, G2/G3 and DECIDE scheduled tasks were also rechecked: none is enabled.

The accompanying [manifest.json](manifest.json) contains the observed mount state, empty inventory, deletion receipts and final resource counts. No training or simulation ran during this cleanup.

## Existing evidence preserved on GitHub

The archives below already existed before this cleanup. Their availability does not depend on Runpod.

| Archive | Contents |
|---|---|
| [Actuator study index](https://github.com/pchatla-arch/anticipatory-balance/blob/bddc6e99e030955f562482ca8c38a93bb09539e4/docs/ACTUATOR_RESULTS.md) | Immutable links to experiments, registrations, episode tables, summaries and limitations |
| [Pinned study snapshot](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33) | Source, frozen configurations, checkpoints, learned weights, paper and figures |
| [Nominal policy checkpoint](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/checkpoints/nominal_s1/000202342400) | Frozen policy checkpoint |
| [World-model deployment weights](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0/weights.npz) | Learned RSSM weights |
| [Repository manuscript](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final/AA228_final_Chatla.pdf) | Archived manuscript PDF; see the index for version limitations |
| [Navigation demonstration](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/video/aa228_results_seed44.mp4) | Existing experiment video |
| [DECIDE recovered results](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/55106f1ffe72f21efe51aa77b1f1787771c956d0/results/recovered_20261206/TWO_SEED_DECISION.md) | Recovered tables, audits and a documented raw-trace recovery limitation |

## Historical raw-data limitation

No historical pods existed when this cleanup began. Their local files therefore could not be inspected or newly copied.

The December 6 DECIDE recovery record explicitly states that original NPZ files were retained on pod-persistent disks and were not uploaded wholesale, and that some first-seed full-rate traces still required recovery. The remaining global volume was empty. This closeout **does not establish a complete backup of every historical raw trace**, and it does not change the qualifications attached to the DECIDE result.

## Verification and review scope

- Confirmed the global-volume mount at `/workspace-global` through `os.path.ismount` and `/proc/mounts`.
- Inspected directory contents with `ls -la` and recursive Python `os.walk`/`lstat`, including dotfiles. The inventory contained zero entries and no errors.
- Verified successful deletion responses and complete, empty resource-list pages after cleanup.
- Re-read the main artifact index and DECIDE recovery note from their pinned GitHub revisions.
- Rechecked experiment schedules for disabled state.

**Claim:** all currently listed Runpod compute and storage resources have been removed, and no files were present in the last surviving global volume.  
**What this does not show:** completeness of older pod-local raw-data backups, a new scientific result, a fresh reproduction run, or approval of a research/release gate.  
**Review:** Claude can review this evidence record; Prasuna retains merge and gate decisions.
