#!/usr/bin/env python3
"""Build a portable, hash-verified review packet; never run simulation.

All selected working-tree source/artifact bytes must match --source-commit.
The PDF, render manifest and PDF QA record are derived-file exceptions: their
manuscript hash and immutable link base must refer to that source commit, but
the packet does not claim those new PDF bytes are contained in that commit.

Runtime snapshots come from Git objects at 3e76c945. Lightweight raw metadata
comes from scientific results 756b9c97. Full traces/checkpoints are excluded.
Only Python's standard library and Git are required. No network is contacted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import zipfile


REPOSITORY_URL = "https://github.com/pchatla-arch/anticipatory-balance"
RUNTIME_COMMIT = "3e76c94525952cd1c6ed0b3b455759a06809bc2e"
RESULTS_COMMIT = "756b9c97887a0c97301f8fc227c9c4c25e2c5254"
CORRECTED_AUDITOR_COMMIT = "b0abafeae365b87a61784c8793dfed7302e01a57"
SUMMARIZER_COMMIT = "41a7cda7521118d5c568f3f3feeb5889d494f6f4"
RUN_ID = "g3_screen_20261129T035505Z_2183bc"
A = "docs/adaptive_execution"
R = f"{A}/review_audits/2026-11-28"
G = f"{R}/g3_screen"
MANUSCRIPT = f"{A}/Course_Report_20261127_Draft.md"
PDF = f"{A}/Course_Report_20261128_Review.pdf"
RENDER = f"{A}/Course_Report_20261128_Review.render.json"
PDF_QA = f"{A}/Course_Report_20261128_Review.qa.json"
SELF = f"{A}/report_tools/build_claude_review_packet.py"
ARMS = (
    "healthy_none", "healthy_gate", "moderate_none", "moderate_gate",
    "severe_none", "severe_gate", "severe_inverse", "healthy_none_repeat",
    "moderate_none_repeat",
)
SOURCE_FILES = (
    MANUSCRIPT, f"{A}/README.md", f"{A}/report_tools/README.md",
    f"{A}/CLAUDE_REVIEW_HANDOFF_20261128.md", f"{A}/NEXT_ACTIONS_20261128.md",
    f"{A}/G3_SCREEN_READINESS_20261128.md", f"{A}/G3_INSTRUMENTED_SCREEN_20261128.json",
    f"{A}/G3_PAIRED_NAVIGATION_PROTOCOL.json", f"{A}/PROJECT_PLAN_AND_REVIEW_HANDOFF.md",
    f"{A}/EXPERIMENT_TRACKER.md", f"{A}/S1b_raw_data_diagnosis.md",
    f"{A}/frozen/heuristic_d756c37.json", f"{A}/report_tools/build_review_pdf.py", SELF,
    f"{R}/S1B_ANALYSIS_20261128.md", f"{R}/s1b_all32_audit.json", f"{R}/cpu_v1_864_audit.json",
    f"{R}/audit_s1b_all_traces.py", f"{R}/audit_cpu_v1_csv.py", f"{R}/plot_s1b_audit.py",
    f"{R}/figures/s1b_gpu_cells.csv", f"{R}/figures/s1b_gpu_phases.csv", f"{R}/figures/s1b_cpu_cells.csv",
    f"{R}/figures/s1b_gpu_phases.png", f"{R}/figures/s1b_cpu_limitations.png",
    f"{G}/G3_SCREEN_ANALYSIS_20261128.md", f"{G}/corrected_independent_audit.json",
    f"{G}/retrospective_summary.json", f"{G}/episode_summary.csv", f"{G}/analysis_artifact_manifest.json",
    f"{G}/TERMINAL_APPROACH_ANALYSIS_20261128.md", f"{G}/terminal_approach_audit.json",
    f"{G}/terminal_approach_verification.json", f"{G}/external_provider_stop_receipt.json",
    f"{G}/figures/trajectories.png", f"{G}/figures/outcome_phase_diagnostics.png",
    f"{G}/figures/trajectories.pdf", f"{G}/figures/outcome_phase_diagnostics.pdf",
    f"{G}/figures/g3_implemented_architecture.png", f"{G}/figures/g3_implemented_architecture.pdf",
    f"{G}/figures/g3_implemented_architecture.svg",
    f"{G}/video/README.md", f"{G}/video/g3_screen_overview.mp4", f"{G}/video/g3_screen_healthy.mp4",
    f"{G}/video/g3_screen_moderate.mp4", f"{G}/video/g3_screen_severe.mp4",
    f"{G}/video/g3_screen_overview_preview.png", f"{G}/video/g3_screen_video_audit.json",
    f"{G}/video/g3_screen_video_visual_review.json", f"{G}/video/make_g3_screen_videos.py",
    f"{G}/architecture_reproduction/README.md", f"{G}/architecture_reproduction/draw_g3_architecture.py",
    f"{G}/architecture_reproduction/g3_architecture_provenance.json",
    f"{G}/architecture_reproduction/visual_review.json",
    "scripts/audit_g3_instrumented.py", "scripts/summarize_g3_screen.py",
    "scripts/analyze_g3_terminal_approach.py",
)
RUNTIME_FILES = (
    "scripts/eval_g3_depth_actuator.py", "scripts/depth_detector.py",
    "foresight/adaptive/actuator_env.py", "foresight/adaptive/single_causal_controller.py",
    "foresight/adaptive/estimation.py", "foresight/adaptive/sensing.py", "foresight/adaptive/telemetry.py",
    "foresight/adaptive/obstacle_depth.py", "foresight/adaptive/obstacle_route.py",
    "foresight/adaptive/obstacle_scene_xml.py", "foresight/adaptive/navigation_evidence.py",
    "foresight/eval/rollout.py", "foresight/envs/g1_impact/impact_joystick.py",
    "foresight/envs/g1_impact/parent_shim.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def git(repo, *args):
    proc = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(proc.returncode == 0, f"Git read failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def git_root(path):
    return Path(git(path, "rev-parse", "--show-toplevel").decode().strip()).resolve()


def exact_commit(repo, value):
    require(bool(re.fullmatch(r"[0-9a-f]{40}", value)), "Use a full immutable lowercase 40-character commit SHA")
    actual = git(repo, "rev-parse", "--verify", value + "^{commit}").decode().strip()
    require(actual == value, f"Commit resolution mismatch: {value}")
    return actual


def safe_path(value):
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.parts and all(p not in (".", "..", "") for p in path.parts),
            f"Unsafe archive path: {value}")
    require("\\" not in value and "\x00" not in value and "\n" not in value and "\r" not in value,
            f"Unsupported archive path: {value}")
    require(not any(p in (".git", ".env", "__pycache__") for p in path.parts), f"Excluded archive path: {value}")
    require(path.suffix != ".jsonl" and "checkpoints" not in path.parts, f"Full raw trace/checkpoint excluded: {value}")
    return path.as_posix()


def verified_working_file(repo, commit, relative):
    relative = safe_path(relative)
    path = repo / relative
    require(path.is_file() and not path.is_symlink(), f"Missing or symlinked input: {relative}")
    require(path.resolve().is_relative_to(repo), f"Input escapes repository: {relative}")
    raw = path.read_bytes()
    expected = git(repo, "rev-parse", f"{commit}:{relative}").decode().strip()
    info = fingerprint(raw)
    require(info["git_blob_sha1"] == expected, f"Working input differs from {commit}: {relative}")
    return raw, {"kind": "verified_git_worktree_file", "repository_url": REPOSITORY_URL,
                 "commit": commit, "repository_path": relative, "matches_commit": True, **info}


def snapshot(repo, commit, relative):
    relative = safe_path(relative)
    raw = git(repo, "show", f"{commit}:{relative}")
    expected = git(repo, "rev-parse", f"{commit}:{relative}").decode().strip()
    info = fingerprint(raw)
    require(info["git_blob_sha1"] == expected, f"Runtime object integrity mismatch: {relative}")
    return raw, {"kind": "runtime_git_object_snapshot", "repository_url": REPOSITORY_URL,
                 "commit": commit, "repository_path": relative, "matches_commit": True, **info}


def derived_pdf_files(repo, source_commit, manuscript_raw, renderer_raw):
    paths = (PDF, RENDER, PDF_QA)
    raws = {}
    for relative in paths:
        path = repo / relative
        require(path.is_file() and not path.is_symlink(), f"Missing derived input: {relative}")
        require(path.resolve().is_relative_to(repo), f"Derived file escapes repository: {relative}")
        raws[relative] = path.read_bytes()
    render, qa = json.loads(raws[RENDER]), json.loads(raws[PDF_QA])
    md_sha = fingerprint(manuscript_raw)["sha256"]
    pdf_sha = fingerprint(raws[PDF])["sha256"]
    expected_base = f"{REPOSITORY_URL}/blob/{source_commit}/{A}/"
    require(render["input_sha256"] == md_sha, "Render manifest does not use the pinned manuscript bytes")
    require(render["output_sha256"] == pdf_sha, "PDF differs from its render manifest")
    require(render["link_base_url"] == expected_base, "PDF link base is not the selected immutable source commit")
    require(Path(render["input"]).name == PurePosixPath(MANUSCRIPT).name, "Unexpected manuscript named by renderer")
    require(qa["source_commit"] == source_commit, "PDF QA names a different manuscript source commit")
    require(qa["manuscript_path_in_repository"] == MANUSCRIPT, "PDF QA names a different manuscript")
    require(qa["manuscript_sha256"] == md_sha and qa["pdf_sha256"] == pdf_sha, "PDF QA content hashes differ")
    require(qa["render_manifest_sha256"] == fingerprint(raws[RENDER])["sha256"], "PDF QA render-manifest hash differs")
    require(qa["renderer_sha256"] == fingerprint(renderer_raw)["sha256"], "PDF QA renderer hash differs from pinned renderer")
    require(qa.get("manuscript_bytes_match_immutable_commit") is True, "PDF QA does not certify pinned manuscript bytes")
    require(qa.get("manuscript_modified_by_render_or_qa") is False, "PDF QA reports manuscript mutation")
    require(qa.get("status") == "review_pdf_render_and_all_page_qa_passed", "PDF QA is not final/passed")
    for field in ("content_qa", "geometry_qa", "visual_qa"):
        require(qa.get(field, {}).get("pass") is True, f"PDF QA lacks passing {field}")
    require(qa["page_count"] == render["page_count"] > 0, "PDF page counts differ")
    result = {}
    for relative, raw in raws.items():
        # A may contain an older PDF. Explicitly report whether its bytes match;
        # never replace the derived-file origin with an unverified commit claim.
        existing = subprocess.run(["git", "--no-replace-objects", "-C", str(repo),
                                   "rev-parse", f"{source_commit}:{relative}"], capture_output=True, text=True)
        info = fingerprint(raw)
        present = existing.returncode == 0 and existing.stdout.strip() == info["git_blob_sha1"]
        result[relative] = (raw, {"kind": "derived_review_document", "manuscript_source_commit": source_commit,
            "manuscript_repository_path": MANUSCRIPT, "manuscript_sha256": md_sha,
            "immutable_link_base": expected_base, "same_bytes_present_at_source_commit": present,
            "not_assumed_to_be_committed_at_manuscript_source_revision": True, **info})
    return result


def resolve_results(path):
    path = path.resolve()
    run = next((p for p in (path / "results" / RUN_ID, path / RUN_ID, path)
                if p.name == RUN_ID and (p / "execution_manifest.json").is_file()), None)
    require(run is not None, f"Cannot locate {RUN_ID} under --results-root")
    repo = git_root(run)
    exact_commit(repo, RESULTS_COMMIT)
    require(run.relative_to(repo).as_posix() == f"results/{RUN_ID}", "Results run has an unexpected published path")
    return repo, run


def verify_payload_relations(payload):
    def raw(name):
        require(name in payload, f"Missing packet dependency: {name}")
        return payload[name]

    def data(name):
        return json.loads(raw(name))

    manifest = data(f"{G}/analysis_artifact_manifest.json")
    for name, expected in manifest["analysis_files"].items():
        relative = f"{G}/{safe_path(name)}"
        require(fingerprint(raw(relative))["sha256"] == expected, f"Analysis artifact hash mismatch: {relative}")
    video = data(f"{G}/video/g3_screen_video_audit.json")
    require(video["results_commit"] == RESULTS_COMMIT and video["source_commit"] == RUNTIME_COMMIT,
            "Video provenance references a different experiment")
    for output in video["outputs"]:
        relative = f"{G}/video/{safe_path(output['filename'])}"
        require(fingerprint(raw(relative))["sha256"] == output["hashes"]["sha256"], f"Video hash mismatch: {relative}")
    require(fingerprint(raw(f"{G}/video/g3_screen_video_visual_review.json"))["sha256"] == video["visual_review"]["sha256"],
            "Video visual-review hash mismatch")
    require(fingerprint(raw(f"{G}/video/make_g3_screen_videos.py"))["sha256"] == video["script_hashes"]["sha256"],
            "Video reproduction script hash mismatch")
    arch = data(f"{G}/architecture_reproduction/g3_architecture_provenance.json")
    require(arch["source_evidence"]["source_commit"] == RUNTIME_COMMIT, "Architecture source pin differs")
    for output in arch["drawing"]["outputs"]:
        relative = f"{G}/figures/{safe_path(output['filename'])}"
        require(fingerprint(raw(relative))["sha256"] == output["sha256"], f"Architecture hash mismatch: {relative}")
    require(fingerprint(raw(f"{G}/architecture_reproduction/draw_g3_architecture.py"))["sha256"] == arch["script_sha256"],
            "Architecture reproduction script hash mismatch")
    # Preserve the main manuscript's relative image/link destinations offline.
    for target in re.findall(r"\]\(([^)]+)\)", raw(MANUSCRIPT).decode()):
        if target.startswith(("https:", "http:", "#")):
            continue
        relative = f"{A}/{safe_path(target.split('#', 1)[0])}"
        require(relative in payload, f"Manuscript relative target is omitted: {target}")
    return {"analysis_artifact_manifest": "matched", "video_outputs_and_provenance": "matched",
            "architecture_outputs_and_provenance": "matched", "manuscript_relative_targets": "included",
            "video_redecoded_by_packet_assembler": False}


def start_here(source_commit, runtime_prefix):
    return f"""# Start here: independent Claude review packet

## Reading order

1. [Current review handoff]({A}/CLAUDE_REVIEW_HANDOFF_20261128.md) and [next actions]({A}/NEXT_ACTIONS_20261128.md).
2. [Review PDF]({PDF}) and its [editable Markdown source]({MANUSCRIPT}). The older date in the Markdown filename is retained; these are the current verified bytes.
3. [Nine-arm analysis]({G}/G3_SCREEN_ANALYSIS_20261128.md), [episode CSV]({G}/episode_summary.csv), [corrected audit]({G}/corrected_independent_audit.json), and [retrospective diagnostics]({G}/retrospective_summary.json).
4. [Terminal-approach analysis]({G}/TERMINAL_APPROACH_ANALYSIS_20261128.md), its [audit]({G}/terminal_approach_audit.json), and [verification]({G}/terminal_approach_verification.json).
5. [S1b report]({R}/S1B_ANALYSIS_20261128.md), [32 GPU episode audit]({R}/s1b_all32_audit.json), and [864 CPU-record audit]({R}/cpu_v1_864_audit.json).
6. [Actual nine-arm overview]({G}/video/g3_screen_overview.mp4), [video guide]({G}/video/README.md), or [PNG overview]({G}/video/g3_screen_overview_preview.png). Larger healthy, moderate and severe views are alongside the overview.

## Provenance and scope

| Material | Immutable revision |
|---|---|
| Handoff, manuscript, report artifacts and analysis tools | `{source_commit}` |
| Runtime actually executed by the nine-arm screen | `{RUNTIME_COMMIT}` |
| Raw scientific experiment records | `{RESULTS_COMMIT}` |
| Corrected auditor (reporting scope correction only) | `{CORRECTED_AUDITOR_COMMIT}` |
| Original post-run summarizer | `{SUMMARIZER_COMMIT}` |

The PDF, render manifest and PDF QA record were generated from the pinned
manuscript hash and use that source revision for relative GitHub links. They may
have been generated **after** that commit. The manifest explicitly reports
whether their exact bytes exist at that revision; it does not assume they do.

The experiment has **one development scenario seed**, seven distinct condition
cells and two same-seed repeats. Nine arms are not nine independent scenarios.
The original 72-row study is unexecuted. Goal/timeout/fall-flag outcomes and
failure-window coverage precede tracking-error comparisons. A fall/termination
flag is not independent physical-fall adjudication; configured cylinder-contact
counts are not full-body or swept-substep clearance. Held video frames are
explicitly labeled and contain no additional physics.

The corrected audit changes the scope of a phase offset peak from legs to all
joints and retains a separately named leg peak. Runtime behavior, raw records,
task outcomes and primary metrics are unchanged. Joint-split, pairing and
terminal-approach analyses are retrospective. Inspect the new handoff for the
review questions and unresolved scientific claims; historical sections in older
project files remain dated records rather than current instructions.

## What is included, and what requires GitHub

Repository-relative source/report paths are preserved. The `results/{RUN_ID}/`
subtree contains the pinned execution manifest, final status, original aggregate
audit and each arm's status, configuration and episode manifest. Runtime code is
snapshotted under `{runtime_prefix}/`, preserving its internal repository paths.
The current three analysis scripts are included at `scripts/`.

This is a **portable review packet, not a full offline raw-data recomputation
package**. Full per-tick `control_trace.jsonl` files (about 67.2 MB uncompressed),
the rest of the raw-data archive, model/checkpoint weights, external simulator
dependencies and historical S1a/CPU raw datasets remain at their pinned GitHub
revisions. Credentials and access tokens are never selected for this packet.
The full traces are required to independently recompute the numerical audits;
summary JSON/CSV and recorded verification receipts alone do not establish that
the reviewer has rerun those calculations. Historical raw-data pins are recorded
inside the S1b audits.

- [Pinned nine-arm raw records]({REPOSITORY_URL}/tree/{RESULTS_COMMIT}/results/{RUN_ID})
- [Pinned runtime source]({REPOSITORY_URL}/tree/{RUNTIME_COMMIT})
- [Pinned manuscript and analysis snapshot]({REPOSITORY_URL}/tree/{source_commit})

Some original provenance records retain absolute machine paths and list preview
files that are not shipped. Treat those paths as recorded provenance, not paths
available on the reviewer's computer. `PACKET_MANIFEST.json` provides the actual
portable entry names, content hashes, origin revisions and runtime snapshot list.
The rendered paper already embeds its five figures; the same PNG assets and
relative Markdown targets are included separately.

## Integrity

`SHA256SUMS` covers every payload file plus `PACKET_MANIFEST.json`; it excludes
itself to avoid a recursive checksum. The assembler nevertheless reopens the ZIP
and hashes **every entry**, including `SHA256SUMS`, against the exact assembled
bytes. The external `.sha256` sidecar covers the entire ZIP, including its checksum
file. A separate assembly verification record reports these checks. Preserve
the source pins when quoting a result or proposing a correction.

This packet requests review of the saved work and next-action recommendations.
It does not launch, schedule or authorize another simulation experiment.
""".encode()


def assemble(source_repo, results_root, source_commit, out):
    repo = git_root(source_repo.resolve())
    source_commit = exact_commit(repo, source_commit)
    exact_commit(repo, RUNTIME_COMMIT)
    results_repo, run = resolve_results(results_root)
    out = out.resolve()
    require(out.suffix.lower() == ".zip", "--out must name a new .zip file")
    require(not out.is_relative_to(results_repo), "Never write a packet into the read-only results checkout")
    sidecars = [out, out.with_suffix(".manifest.json"), out.with_suffix(".verification.json"), Path(str(out) + ".sha256")]
    require(not any(p.exists() for p in sidecars), "Packet output or a sidecar already exists; choose a fresh --out")
    payload, origins, working_checks = {}, {}, []

    def add(name, raw, origin):
        name = safe_path(name)
        require(name not in payload, f"Duplicate archive entry: {name}")
        payload[name] = raw
        origins[name] = origin

    def add_source(relative):
        if relative in payload:
            return
        raw, origin = verified_working_file(repo, source_commit, relative)
        add(relative, raw, origin)
        working_checks.append((repo / relative, fingerprint(raw)["sha256"]))

    for relative in SOURCE_FILES:
        add_source(relative)
    # Include every object covered by the analysis artifact manifest, including
    # compact vector plots and the published closeout receipt.
    analysis_manifest = json.loads(payload[f"{G}/analysis_artifact_manifest.json"])
    for relative in analysis_manifest["analysis_files"]:
        add_source(f"{G}/{safe_path(relative)}")
    for relative, (raw, origin) in derived_pdf_files(
            repo, source_commit, payload[MANUSCRIPT], payload[f"{A}/report_tools/build_review_pdf.py"]).items():
        add(relative, raw, origin)
        working_checks.append((repo / relative, fingerprint(raw)["sha256"]))

    raw_metadata = ["execution_manifest.json", "screen_status.json", "independent_audit.json"]
    raw_metadata += [f"{arm}/{name}" for arm in ARMS
                     for name in ("run_status.json", "config.json", "episode_manifest.json")]
    for relative in raw_metadata:
        path = f"results/{RUN_ID}/{relative}"
        raw, origin = verified_working_file(results_repo, RESULTS_COMMIT, path)
        origin["kind"] = "pinned_scientific_results_metadata"
        add(path, raw, origin)
        working_checks.append((results_repo / path, fingerprint(raw)["sha256"]))
    execution = json.loads(payload[f"results/{RUN_ID}/execution_manifest.json"])
    status = json.loads(payload[f"results/{RUN_ID}/screen_status.json"])
    original = json.loads(payload[f"results/{RUN_ID}/independent_audit.json"])
    require(execution["source_commit"] == RUNTIME_COMMIT, "Unexpected experiment runtime source")
    require([a["id"] for a in execution["arms"]] == list(ARMS), "Unexpected scheduled arm order")
    require(status["stage"] == "COMPLETED_DEVELOPMENT_SCREEN" and set(status["completed_episodes"]) == set(ARMS),
            "Scientific screen is not complete")
    require(original["audit_pass"] is True and original["execution_complete"] is True, "Original scientific audit did not pass")
    require(fingerprint(payload[f"{A}/frozen/heuristic_d756c37.json"])["sha256"] == execution["heuristic_sha256"],
            "Frozen heuristic differs from the executed manifest")

    runtime_prefix = f"snapshots/runtime_{RUNTIME_COMMIT[:8]}"
    runtime_snapshot_records = []
    for relative in RUNTIME_FILES:
        raw, origin = snapshot(repo, RUNTIME_COMMIT, relative)
        name = f"{runtime_prefix}/{relative}"
        add(name, raw, origin)
        runtime_snapshot_records.append({"archive_path": name, **origin})

    cross_checks = verify_payload_relations(payload)
    add("START_HERE.md", start_here(source_commit, runtime_prefix),
        {"kind": "generated_packet_guide", "assembler_source_commit": source_commit,
         "assembler_repository_path": SELF, "assembler_sha256": fingerprint(payload[SELF])["sha256"]})
    manifest = {"schema_version": 1, "kind": "CLAUDE_PORTABLE_REVIEW_PACKET",
        "repository_url": REPOSITORY_URL, "source_commit": source_commit,
        "runtime_source_commit": RUNTIME_COMMIT, "scientific_results_commit": RESULTS_COMMIT,
        "full_offline_raw_data_recomputation_possible": False,
        "excluded": ["full control_trace.jsonl files", "full raw-data archive and historical raw datasets",
                     "checkpoint/model weights", "external simulator dependencies", "credentials and tokens"],
        "derived_pdf_rule": "PDF/render/QA bytes are verified against the pinned manuscript, renderer, QA record and link base; they are not assumed present at source_commit.",
        "cross_checks": cross_checks, "runtime_snapshots": runtime_snapshot_records,
        "payload_entry_count": len(payload), "payload_uncompressed_bytes": sum(map(len, payload.values())),
        "entries": {name: {**fingerprint(raw), "origin": origins[name]} for name, raw in sorted(payload.items())},
        "checksum_rule": "SHA256SUMS covers payload and PACKET_MANIFEST.json, excluding itself. Assembly verifies every ZIP entry against its source bytes; the external ZIP SHA256 covers the complete archive."}
    payload["PACKET_MANIFEST.json"] = json_bytes(manifest)
    checksums = "".join(f"{fingerprint(raw)['sha256']}  {name}\n" for name, raw in sorted(payload.items()))
    payload["SHA256SUMS"] = checksums.encode()

    # Verify all selected on-disk inputs still equal the once-read snapshots.
    for path, expected in working_checks:
        require(fingerprint(path.read_bytes())["sha256"] == expected, f"Input changed during assembly: {path}")
    stamp = datetime.fromtimestamp(int(git(repo, "show", "-s", "--format=%ct", source_commit)), timezone.utc)
    date_tuple = (max(1980, stamp.year), stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second)
    out.parent.mkdir(parents=True, exist_ok=True)
    created_outputs = []

    def write_new(path, data):
        with path.open("xb") as handle:
            created_outputs.append(path)
            handle.write(data)

    try:
        with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=False) as archive:
            created_outputs.append(out)
            for name, raw in sorted(payload.items()):
                info = zipfile.ZipInfo(name, date_time=date_tuple)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        verified = []
        with zipfile.ZipFile(out) as archive:
            require(len(archive.namelist()) == len(set(archive.namelist())) == len(payload), "ZIP entry count/uniqueness mismatch")
            require(set(archive.namelist()) == set(payload), "ZIP entry names differ from the assembled payload")
            require(archive.testzip() is None, "ZIP CRC verification failed")
            for name, expected in sorted(payload.items()):
                actual = archive.read(name)
                require(fingerprint(actual) == fingerprint(expected), f"ZIP entry bytes/hash differ: {name}")
                verified.append({"path": name, "bytes": len(actual), "sha256": fingerprint(actual)["sha256"]})
        zip_info = fingerprint(out.read_bytes())
        verification = {"schema_version": 1, "status": "ALL_ZIP_ENTRIES_HASH_VERIFIED",
            "zip_filename": out.name, "zip_bytes": zip_info["bytes"], "zip_sha256": zip_info["sha256"],
            "source_commit": source_commit, "runtime_source_commit": RUNTIME_COMMIT,
            "scientific_results_commit": RESULTS_COMMIT, "zip_entry_count": len(verified),
            "payload_entry_count": manifest["payload_entry_count"],
            "manifest_sha256": fingerprint(payload["PACKET_MANIFEST.json"])["sha256"],
            "sha256sums_sha256": fingerprint(payload["SHA256SUMS"])["sha256"],
            "verified_entries": verified, "cross_checks": cross_checks,
            "video_redecoded": False, "simulation_runs_added": 0}
        write_new(out.with_suffix(".manifest.json"), payload["PACKET_MANIFEST.json"])
        write_new(out.with_suffix(".verification.json"), json_bytes(verification))
        write_new(Path(str(out) + ".sha256"), f"{zip_info['sha256']}  {out.name}\n".encode())
        return verification
    except BaseException:
        # Only outputs created by this invocation are removed. Inputs are read-only.
        for path in created_outputs:
            if path.exists():
                path.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = assemble(args.source_repo, args.results_root, args.source_commit, args.out)
    print(json.dumps({k: report[k] for k in ("status", "zip_filename", "zip_bytes", "zip_sha256",
                     "zip_entry_count", "source_commit", "manifest_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        raise SystemExit(2)
