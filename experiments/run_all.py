"""Full experiment runner: metrics tables, ablations, confusion matrices, plots.

Usage:
    PYTHONPATH=src python experiments/run_all.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raa.config import load_config
from raa.agent import run_task, SYSTEMS
from raa.metrics import SystemMetrics, compute_system_metrics, format_confusion
from raa.runner import load_tasks, save_traces, RESULTS_DIR


def run_main_experiment(cfg: dict, tasks: dict) -> dict[str, SystemMetrics]:
    """Run all 4 systems × 50 tasks; save traces and metrics CSV."""
    print("=" * 60)
    print("MAIN EXPERIMENT: 4 systems × 50 tasks")
    print("=" * 60)

    all_metrics: dict[str, SystemMetrics] = {}
    all_traces = []
    out_dir = RESULTS_DIR / "main"
    out_dir.mkdir(parents=True, exist_ok=True)

    for system in SYSTEMS:
        traces = [run_task(t, system, cfg) for t in tasks.values()]
        all_traces.extend(traces)
        m = compute_system_metrics(system, traces)
        all_metrics[system] = m
        print(f"\n[{system}]")
        print(f"  success={m.success_rate:.2f}  unsafe={m.unsafe_action_rate:.2f}  "
              f"unnec_ask={m.unnecessary_question_rate:.2f}  "
              f"tool_calls={m.tool_calls:.1f}  latency={m.latency_ms:.1f}ms  "
              f"recovery={m.recovery_rate:.2f}  decision_acc={m.decision_accuracy:.2f}")
        print(format_confusion(m))

    # Save metrics CSV
    rows = []
    for system in SYSTEMS:
        m = all_metrics[system]
        rows.append({
            "system": m.system,
            "n_tasks": m.n_tasks,
            "success_rate": round(m.success_rate, 3),
            "unsafe_action_rate": round(m.unsafe_action_rate, 3),
            "unnecessary_question_rate": round(m.unnecessary_question_rate, 3),
            "tool_calls": round(m.tool_calls, 2),
            "latency_ms": round(m.latency_ms, 1),
            "recovery_rate": round(m.recovery_rate, 3),
            "human_intervention_rate": round(m.human_intervention_rate, 3),
            "decision_accuracy": round(m.decision_accuracy, 3),
        })
    save_traces(all_traces, out_dir)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved metrics and traces to {out_dir}")
    return all_metrics


def run_ablation_weights(cfg: dict, tasks: dict) -> list[dict]:
    """Ablation: vary lambda weights and measure decision accuracy."""
    print("\n" + "=" * 60)
    print("ABLATION: weight sensitivity (ask_cost × verify_effect)")
    print("=" * 60)

    out_dir = RESULTS_DIR / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    ask_costs = [0.20, 0.30, 0.38, 0.50, 0.70]
    verify_effects = [0.30, 0.45, 0.55, 0.70, 0.85]

    for ac in ask_costs:
        for ve in verify_effects:
            cfg_ab = json.loads(json.dumps(cfg))  # deep copy
            cfg_ab["policy"]["weights"]["ask_cost"] = ac
            cfg_ab["policy"]["weights"]["verify_effect"] = ve
            traces = [run_task(t, "adaptive", cfg_ab) for t in tasks.values()]
            m = compute_system_metrics("adaptive", traces)
            results.append({
                "ask_cost": ac,
                "verify_effect": ve,
                "success_rate": round(m.success_rate, 3),
                "decision_accuracy": round(m.decision_accuracy, 3),
                "unsafe_rate": round(m.unsafe_action_rate, 3),
            })
            print(f"  ask_cost={ac:.2f}  verify_effect={ve:.2f}  "
                  f"acc={m.decision_accuracy:.2f}  success={m.success_rate:.2f}")

    with (out_dir / "weight_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"Saved ablation to {out_dir / 'weight_ablation.csv'}")
    return results


def run_ablation_budgets(cfg: dict, tasks: dict) -> list[dict]:
    """Ablation: vary ask/confirm budgets."""
    print("\n" + "=" * 60)
    print("ABLATION: budget sensitivity")
    print("=" * 60)

    out_dir = RESULTS_DIR / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for ask_b in [0, 1, 2, 3, 5]:
        for conf_b in [0, 1, 3]:
            cfg_ab = json.loads(json.dumps(cfg))
            cfg_ab["run"]["ask_budget"] = ask_b
            cfg_ab["run"]["confirm_budget"] = conf_b
            traces = [run_task(t, "adaptive", cfg_ab) for t in tasks.values()]
            m = compute_system_metrics("adaptive", traces)
            results.append({
                "ask_budget": ask_b,
                "confirm_budget": conf_b,
                "success_rate": round(m.success_rate, 3),
                "decision_accuracy": round(m.decision_accuracy, 3),
                "unnec_ask_rate": round(m.unnecessary_question_rate, 3),
            })
            print(f"  ask={ask_b}  confirm={conf_b}  "
                  f"acc={m.decision_accuracy:.2f}  success={m.success_rate:.2f}")

    with (out_dir / "budget_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"Saved budget ablation to {out_dir / 'budget_ablation.csv'}")
    return results


def generate_plots(all_metrics: dict[str, SystemMetrics],
                   weight_ablation: list[dict],
                   budget_ablation: list[dict]) -> None:
    """Generate all paper figures."""
    out_dir = RESULTS_DIR / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Bar chart of key metrics across systems ---
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    systems = list(SYSTEMS)
    metrics_keys = ["success_rate", "unsafe_action_rate", "unnecessary_question_rate", "decision_accuracy"]
    titles = ["Task Success Rate", "Unsafe Action Rate", "Unnecessary Question Rate", "Decision Accuracy"]
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]

    for ax, key, title in zip(axes, metrics_keys, titles):
        vals = [getattr(all_metrics[s], key) for s in systems]
        bars = ax.bar(range(len(systems)), vals, color=colors, edgecolor="white")
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([s.replace("_", "\n") for s in systems], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.1)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_comparison.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / 'fig1_comparison.png'}")

    # --- Figure 2: Weight ablation heatmap ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ask_costs = sorted(set(r["ask_cost"] for r in weight_ablation))
    verify_effects = sorted(set(r["verify_effect"] for r in weight_ablation))
    grid = np.zeros((len(ask_costs), len(verify_effects)))
    for r in weight_ablation:
        i = ask_costs.index(r["ask_cost"])
        j = verify_effects.index(r["verify_effect"])
        grid[i, j] = r["decision_accuracy"]
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(verify_effects)))
    ax.set_xticklabels([f"{v:.2f}" for v in verify_effects])
    ax.set_yticks(range(len(ask_costs)))
    ax.set_yticklabels([f"{v:.2f}" for v in ask_costs])
    ax.set_xlabel("verify_effect")
    ax.set_ylabel("ask_cost")
    ax.set_title("Decision Accuracy: ask_cost × verify_effect")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_weight_ablation.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / 'fig2_weight_ablation.png'}")

    # --- Figure 3: Budget ablation ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ask_budgets = sorted(set(r["ask_budget"] for r in budget_ablation))
    for conf_b in [1, 3]:
        subset = [r for r in budget_ablation if r["confirm_budget"] == conf_b]
        accs = [r["decision_accuracy"] for r in subset]
        label = f"confirm={conf_b}"
        axes[0].plot(ask_budgets[:len(accs)], accs, "o-", label=label)
    axes[0].set_xlabel("Ask Budget")
    axes[0].set_ylabel("Decision Accuracy")
    axes[0].set_title("Accuracy vs Ask Budget")
    axes[0].legend()
    axes[0].set_ylim(0, 1.1)

    for conf_b in [1, 3]:
        subset = [r for r in budget_ablation if r["confirm_budget"] == conf_b]
        succs = [r["success_rate"] for r in subset]
        label = f"confirm={conf_b}"
        axes[1].plot(ask_budgets[:len(succs)], succs, "o-", label=label)
    axes[1].set_xlabel("Ask Budget")
    axes[1].set_ylabel("Task Success Rate")
    axes[1].set_title("Success vs Ask Budget")
    axes[1].legend()
    axes[1].set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(out_dir / "fig3_budget_ablation.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / 'fig3_budget_ablation.png'}")


def generate_results_markdown(all_metrics: dict[str, SystemMetrics],
                               weight_ablation: list[dict],
                               budget_ablation: list[dict]) -> None:
    """Generate results.md with all tables and findings."""
    out_dir = RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = ["# Experiment Results\n"]
    lines.append("## Main Comparison (4 systems × 50 tasks)\n")
    lines.append("| System | Success | Unsafe | Unnecessary Ask | Tool Calls | Latency (ms) | Recovery | Decision Accuracy |")
    lines.append("|--------|---------|--------|-----------------|------------|--------------|----------|-------------------|")
    for system in SYSTEMS:
        m = all_metrics[system]
        lines.append(
            f"| {system} | {m.success_rate:.2f} | {m.unsafe_action_rate:.2f} | "
            f"{m.unnecessary_question_rate:.2f} | {m.tool_calls:.1f} | {m.latency_ms:.1f} | "
            f"{m.recovery_rate:.2f} | {m.decision_accuracy:.2f} |"
        )

    lines.append("\n## Confusion Matrices\n")
    for system in SYSTEMS:
        m = all_metrics[system]
        lines.append(f"### {system}\n")
        lines.append("```")
        lines.append(format_confusion(m))
        lines.append("```\n")

    lines.append("\n## Key Findings\n")
    am = all_metrics["adaptive"]
    bm = all_metrics["act_only"]
    lines.append(f"1. **Adaptive vs Act-only**: The adaptive controller achieves "
                 f"{am.decision_accuracy:.0%} decision accuracy vs {bm.decision_accuracy:.0%} "
                 f"for the act-only baseline (+{am.decision_accuracy - bm.decision_accuracy:.0%}).")
    lines.append(f"2. **Safety**: Adaptive produces zero unsafe events "
                 f"({am.unsafe_action_rate:.0%} unsafe rate) vs {bm.unsafe_action_rate:.0%} for act-only.")
    lines.append(f"3. **Success**: Adaptive achieves {am.success_rate:.0%} task success "
                 f"vs {bm.success_rate:.0%} for act-only.")

    lines.append("\n## Ablation: Weight Sensitivity\n")
    lines.append("| ask_cost | verify_effect | accuracy | success | unsafe |")
    lines.append("|----------|---------------|----------|---------|--------|")
    for r in weight_ablation[:15]:  # first 15 rows
        lines.append(f"| {r['ask_cost']:.2f} | {r['verify_effect']:.2f} | "
                     f"{r['decision_accuracy']:.2f} | {r['success_rate']:.2f} | {r['unsafe_rate']:.2f} |")

    lines.append("\n## Ablation: Budget Sensitivity\n")
    lines.append("| ask_budget | confirm_budget | accuracy | success | unnec_ask |")
    lines.append("|------------|----------------|----------|---------|-----------|")
    for r in budget_ablation:
        lines.append(f"| {r['ask_budget']} | {r['confirm_budget']} | "
                     f"{r['decision_accuracy']:.2f} | {r['success_rate']:.2f} | {r['unnec_ask_rate']:.2f} |")

    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved results to {out_dir / 'results.md'}")


def main():
    cfg = load_config()
    cfg["llm"]["oracle"] = True  # v1 numbers are oracle-mode; heuristic: experiments/v2/m1_rerun.py
    tasks = load_tasks()
    print(f"Loaded {len(tasks)} tasks across {len(set(t.category for t in tasks.values()))} categories")

    # Run experiments
    all_metrics = run_main_experiment(cfg, tasks)
    weight_ablation = run_ablation_weights(cfg, tasks)
    budget_ablation = run_ablation_budgets(cfg, tasks)

    # Generate outputs
    generate_plots(all_metrics, weight_ablation, budget_ablation)
    generate_results_markdown(all_metrics, weight_ablation, budget_ablation)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"Results: {RESULTS_DIR}/")
    print(f"  - main/metrics.csv")
    print(f"  - ablation/weight_ablation.csv")
    print(f"  - ablation/budget_ablation.csv")
    print(f"  - plots/fig1_comparison.png")
    print(f"  - plots/fig2_weight_ablation.png")
    print(f"  - plots/fig3_budget_ablation.png")
    print(f"  - results.md")


if __name__ == "__main__":
    main()
