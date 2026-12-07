#!/usr/bin/env python3
"""Implementation tables for Appendix K, generated from config files (no typed numbers except the
observation layout, which is asserted to sum to the network's input size).

  python scripts/make_spec_tables.py --out paper/aa228_final/tables
Sources: checkpoints/nominal_s1/env_config.json, .../ppo_network_config.json,
checkpoints/finetune_dr_085/finetune_dr_085_train.txt (logged PPO parameters),
foresight/envs/g1_impact/randomize.py, results/bench_dev_wm_v0/declared/registration.json."""
import argparse, json, re
from pathlib import Path


def tex(s):
    return s.replace("_", "\\_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/aa228_final/tables")
    out = Path(ap.parse_args().out)
    env = json.load(open("checkpoints/nominal_s1/env_config.json"))
    net = json.load(open("checkpoints/nominal_s1/000202342400/ppo_network_config.json"))
    reg = json.load(open("results/bench_dev_wm_v0/declared/registration.json"))
    log = Path("checkpoints/finetune_dr_085/finetune_dr_085_train.txt").read_text()
    rand = Path("foresight/envs/g1_impact/randomize.py").read_text()

    # ---- Table: observation terms (layout of the Playground G1 joystick observation) -------------
    sc, lvl = env["noise_config"]["scales"], env["noise_config"]["level"]
    terms = [("base linear velocity", "$v_t$", 3, sc["linvel"]), ("gyro (base angular velocity)", "$\\omega_t$", 3, sc["gyro"]),
             ("projected gravity", "$g_t$", 3, sc["gravity"]), ("velocity command", "$c_t$", 3, None),
             ("joint positions rel. default", "$q_t-q_0$", 29, sc["joint_pos"]), ("joint velocities", "$\\dot q_t$", 29, sc["joint_vel"]),
             ("previous action", "$a_{t-1}$", 29, None), ("gait phase (cos, sin per foot)", "$\\Phi_t$", 4, None)]
    total = sum(d for _, _, d, _ in terms)
    want = net["observation_size"]["state"]["shape"][0]
    assert total == want == 103, (total, want)
    rows = "\n".join(f"{n} & {s} & {d} & {('%g' % (v * lvl)) if v is not None else '--'}\\\\" for n, s, d, v in terms)
    priv = net["observation_size"]["privileged_state"]["shape"][0]
    (out / "spec_obs.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Observation of the frozen walker (policy input, "
        f"{total} numbers; the critic additionally sees a {priv}-number privileged state in training). Noise is the uniform half-width added to the policy's observation "
        "(\\texttt{noise\\_config}, level " + f"{lvl:g}" + ").}\\label{tab:obs}\\footnotesize\n\\begin{tabular}{@{}llrr@{}}\\toprule\nterm & symbol & dim & noise $\\pm\\sigma$\\\\\\midrule\n"
        + rows + "\n\\midrule total & & " + str(total) + " & \\\\\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- Table: networks and PPO -------------------------------------------------------------------
    nf = net["network_factory_kwargs"]
    ppo = dict(re.findall(r"^(\w+): ([0-9.eE+-]+)$", log, re.M))
    need = ["learning_rate", "discounting", "clipping_epsilon", "entropy_cost", "num_minibatches", "batch_size",
            "unroll_length", "num_updates_per_batch", "max_grad_norm"]
    assert all(k in ppo for k in need), [k for k in need if k not in ppo]
    nets = [("policy MLP", "[" + ", ".join(map(str, nf["policy_hidden_layer_sizes"])) + "]", f"in {want}, out {net['action_size']}"),
            ("value MLP", "[" + ", ".join(map(str, nf["value_hidden_layer_sizes"])) + "]", f"in {priv}"),
            ("activation / output", nf["activation"] + " / " + nf["distribution_type"].replace("_", " "), "observations normalized")]
    ppo_rows = [("learning rate", ppo["learning_rate"]), ("discount $\\gamma$", ppo["discounting"]), ("clip $\\epsilon$", ppo["clipping_epsilon"]),
                ("entropy coefficient", ppo["entropy_cost"]), ("minibatches $\\times$ batch", f"{ppo['num_minibatches']} $\\times$ {ppo['batch_size']}"),
                ("unroll length", ppo["unroll_length"]), ("epochs per batch", ppo["num_updates_per_batch"]), ("max grad norm", ppo["max_grad_norm"])]
    (out / "spec_ppo.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Network sizes and PPO settings of the walker (from the checkpoint configuration and the logged training parameters; "
        "fine-tuning stages use the same settings with 2048 environments and 20\\,M steps per stage, the history walker 4096 environments and 100\\,M steps).}\\label{tab:ppo}\\footnotesize\n"
        "\\begin{tabular}{@{}lll@{}}\\toprule module & hidden layers / setting & note\\\\\\midrule\n"
        + "\n".join(f"{a} & {b} & {c}\\\\" for a, b, c in nets) + "\n\\midrule parameter & value & \\\\\\midrule\n"
        + "\n".join(f"{a} & {b} & \\\\" for a, b in ppo_rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- Table: randomization, fault and telemetry --------------------------------------------------
    mv = re.findall(r"minval=(-?[0-9.]+), maxval=(-?[0-9.]+)", rand)
    assert len(mv) == 6, mv
    names = ["foot--floor friction", "joint dry friction (per joint) $\\times$", "joint rotor inertia $\\times$", "link masses $\\times$",
             "torso mass (kg) $+$", "initial joint position (rad) $+$"]
    rng_rows = [(n, f"$\\mathcal U({a},{b})$") for n, (a, b) in zip(names, mv)]
    rng_rows.insert(5, ("projectile mass (kg)", "$\\mathcal U(" + ",".join(f"{x:g}" for x in env["impact"]["mass_range"]) + ")$"))
    tel = reg["telemetry_configs"]["declared"]
    fault = [("leg-servo gain $g$, fine-tuning (12 servos)", "$\\mathcal U(g_{\\min},1)$"),
             ("curriculum $g_{\\min}$ per stage", "0.85, 0.70, 0.55"),
             ("fault probability / onset", "0.5 / first 100 steps"),
             ("telemetry position / torque noise", f"{tel['position_noise_rad']*1000:g}\\,mrad / {tel['torque_noise_nm']:g}\\,N$\\cdot$m"),
             ("telemetry velocity error", f"{tel['velocity_error_rad_s']:g}\\,rad/s"),
             ("telemetry latency / dropout", f"{tel['latency_min']}--{tel['latency_max']} ticks / {tel['dropout']*100:g}\\,\\%"),
             ("RLS forgetting / initial covariance", f"{reg['rls']['forgetting']:g} / {reg['rls']['initial_cov']:g}"),
             ("gain clip", f"[{reg['rls']['gain_min']:g}, {reg['rls']['gain_max']:g}]")]
    (out / "spec_dr.tex").write_text(
        "\\begin{table}[!t]\\centering\\caption{Training-time domain randomization (\\texttt{foresight/envs/g1\\_impact/randomize.py}), the injected fault and the declared telemetry model "
        "(bench registration).}\\label{tab:dr}\\footnotesize\n\\begin{tabular}{@{}ll@{}}\\toprule term & range\\\\\\midrule\n"
        + "\n".join(f"{a} & {b}\\\\" for a, b in rng_rows + fault) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    print("ok", total, priv)


if __name__ == "__main__":
    main()
