"""Build LaTeX tables and vector figures directly from the verified metric files."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INRIA = ROOT / "runs/inria_local"
OUT = ROOT / "report/generated"
DETECTORS = ("YOLOv8n", "Faster R-CNN R50-FPN")
CONDITIONS = ("clean", "jpeg", "occluded", "occluded_jpeg")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Prepare a layout check without finished INRIA results")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    coco = read(ROOT / "runs/coco/metrics.json")
    oi = {detector: info["conditions"] for detector, info in read(ROOT / "runs/openimages/metrics.json").items()}
    datasets = {"COCO": coco, "Open Images": oi}
    if not args.draft:
        if not (INRIA / "table.md").is_file():
            raise ValueError("Complete the local INRIA run before generating report assets")
        inria = read(INRIA / "metrics.json")
        if any(set(inria.get(detector, {})) != set(CONDITIONS) for detector in DETECTORS):
            raise ValueError("INRIA results are incomplete")
        datasets["INRIA (local)"] = inria
    people = read(INRIA / "run.json")["people"]
    detail = ""
    if "INRIA (local)" in datasets:
        models = datasets["INRIA (local)"]
        saw = models[DETECTORS[0]]
        two_stage = models[DETECTORS[1]]
        effect = lambda row: 100 * (row["occluded_jpeg"]["person_ap"] - row["occluded"]["person_ap"])
        detail = (
            f"On the INRIA sample, JPEG changed occluded AP by {effect(saw):+.2f} points for YOLOv8n "
            f"and {effect(two_stage):+.2f} points for Faster R-CNN. At the fixed cutoff, YOLOv8n missed "
            f"{saw['occluded']['fixed']['fn']} people before JPEG and {saw['occluded_jpeg']['fixed']['fn']} after JPEG. "
            f"Faster R-CNN missed {two_stage['occluded']['fixed']['fn']} and {two_stage['occluded_jpeg']['fixed']['fn']}, respectively."
        )
    numbers = r"\newcommand{\InriaPeople}{" + str(people) + "}\n"
    numbers += r"\newcommand{\InriaDetails}{" + detail + "}\n"
    (OUT / "numbers.tex").write_text(numbers, encoding="utf-8")
    slash = chr(92)
    end = " " + slash * 2
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        "Dataset & Detector & Clean & Clean + JPEG & Two rectangles & Two rectangles + JPEG" + end,
        r"\midrule",
    ]
    for dataset, models in datasets.items():
        for name in DETECTORS:
            values = [f"{100 * models[name][condition]['person_ap']:.2f}" for condition in CONDITIONS]
            lines.append(" & ".join((dataset, name, *values)) + end)
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Person AP50--95 in points. Each row evaluates the same scenes and boxes in all four conditions. INRIA rows are from a local copy of the supplied archive.}",
        r"\label{tab:primary}", r"\end{table*}",
    ])
    (OUT / "main_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True, sharex=True, layout="constrained")
    places = np.arange(len(datasets))
    for ax, name in zip(axs, DETECTORS, strict=True):
        clean, occluded = [], []
        for dataset in datasets.values():
            row = dataset[name]
            clean.append(100 * (row["jpeg"]["person_ap"] - row["clean"]["person_ap"]))
            occluded.append(100 * (row["occluded_jpeg"]["person_ap"] - row["occluded"]["person_ap"]))
        ax.barh(places - 0.17, clean, height=0.30, color="#255578", label="Clean")
        ax.barh(places + 0.17, occluded, height=0.30, facecolor="#f3d291", edgecolor="#89561e", hatch="//", label="Occluded")
        ax.axvline(0, color="#303030", lw=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("JPEG effect (AP points)")
        ax.set_yticks(places, list(datasets))
    axs[0].invert_yaxis()
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=8, frameon=False)
    fig.savefig(OUT / "jpeg_effects.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.05), layout="constrained")
    for name, marker, color in zip(DETECTORS, ("o", "s"), ("#245778", "#a35324"), strict=True):
        samples = ["clean", "occluded", "more_occluded"]
        y = [100 * coco[name][condition]["person_ap"] for condition in samples]
        legend = "YOLOv8n" if name.startswith("YOLO") else "Faster R-CNN"
        ax.plot([0, 2, 4], y, marker=marker, label=legend, color=color)
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("Ordinary rectangles per image")
    ax.set_ylabel("Person AP50–95")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    fig.savefig(OUT / "occlusion_severity.pdf")
    plt.close(fig)
    print("Report tables and vector plots generated.")


if __name__ == "__main__":
    main()
