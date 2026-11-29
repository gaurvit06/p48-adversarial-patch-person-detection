"""Write the LaTeX tables, number macros and figures of the report from results/final/metrics.json.

Every number in the report's patch sections comes from here, so the report cannot drift from the logs.
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report/generated"
DETECTORS = {"YOLOv8n": "Nano", "YOLOv8s": "Small", "Faster R-CNN": "Faster"}
PATCHES = {"yolo_s48": "Yolo", "frcnn_s48": "Frcnn", "yolo_s1": "YoloSeedOne", "yolo_s2": "YoloSeedTwo",
           "yolo_person": "YoloPerson"}
VARIANTS = {"": "Atk", "+jpeg": "Jpeg", "+blur": "Blur", "@scale010": "SizeTen", "@scale015": "SizeFifteen",
            "@scale030": "SizeThirty",
            "@tilt30": "TiltThirty", "@tilt60": "TiltSixty", "+jpeg95": "JpegNinetyFive", "+jpeg75": "JpegSeventyFive",
            "@rot30": "RotThirty", "@rot45": "RotFortyFive", "@dark": "Dark", "@bright": "Bright"}
LABELS = {"yolo_s48": "YOLO patch", "frcnn_s48": "F-RCNN patch", "yolo_s1": "YOLO patch, seed 1",
          "yolo_s2": "YOLO patch, seed 2", "yolo_person": "YOLO, per-person loss"}


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def ap(m: dict) -> str:
    return f"{100 * m['person_ap']:.1f}"


def asr(m: dict) -> str:
    return pct(m["attack_success_rate"])


def asr_ci(m: dict) -> str:
    lo, hi = m["attack_success_rate_ci95"]
    return f"{pct(m['attack_success_rate'])} ({100 * lo:.0f}--{100 * hi:.0f})"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS / "final/metrics.json").read_text(encoding="utf-8"))
    run = json.loads((RESULTS / "final/run.json").read_text(encoding="utf-8"))
    end = " " + chr(92) * 2

    macros = {"PatchPeople": run["people"], "PatchScenes": run["images"], "PatchNegatives": run["negatives"]}
    for detector, dname in DETECTORS.items():
        by = metrics[detector]
        for cond, (patch, variant) in {
            "clean": ("Clean", "Base"), "clean_jpeg": ("Clean", "Jpeg"), "clean_blur": ("Clean", "Blur"),
            "gray_patch": ("Gray", "Atk"), "noise_patch": ("Noise", "Atk"),
            "clean_jpeg95": ("Clean", "JpegNinetyFive"), "clean_jpeg75": ("Clean", "JpegSeventyFive"),
            "gray_patch+jpeg": ("Gray", "Jpeg"), "gray_patch+blur": ("Gray", "Blur"),
            "noise_patch+jpeg": ("Noise", "Jpeg"), "noise_patch+blur": ("Noise", "Blur"),
        }.items():
            m = by[cond]
            macros[f"v{dname}{patch}{variant}Ap"] = ap(m)
            macros[f"v{dname}{patch}{variant}Fp"] = m["fixed"]["fp"]
            macros[f"v{dname}{patch}{variant}Misses"] = m["fixed"]["fn"]
            if "attack_success_rate" in m:
                macros[f"v{dname}{patch}{variant}Asr"] = asr(m)
        for name, pname in PATCHES.items():
            for suffix, vname in VARIANTS.items():
                if name + suffix not in by:
                    continue
                m = by[name + suffix]
                base = f"v{dname}{pname}{vname}"
                macros[base + "Ap"] = ap(m)
                macros[base + "Asr"] = asr(m)
                macros[base + "AsrLo"] = f"{100 * m['attack_success_rate_ci95'][0]:.1f}"
                macros[base + "AsrHi"] = f"{100 * m['attack_success_rate_ci95'][1]:.1f}"
                macros[base + "Fp"] = m["fixed"]["fp"]
                macros[base + "Misses"] = m["fixed"]["fn"]
                if suffix == "":
                    for size, value in m["asr_by_size"].items():
                        macros[base + "Size" + size.capitalize()] = f"{100 * value:.0f}"
    for detector, dname in DETECTORS.items():  # controls at the swept sizes
        for ctrl, cname in (("gray_patch", "Gray"), ("noise_patch", "Noise")):
            for suffix, vname in (("@scale010", "SizeTen"), ("@scale015", "SizeFifteen"), ("@scale030", "SizeThirty")):
                if ctrl + suffix in metrics[detector]:
                    macros[f"v{dname}{cname}{vname}Asr"] = asr(metrics[detector][ctrl + suffix])
                    macros[f"v{dname}{cname}{vname}Ap"] = ap(metrics[detector][ctrl + suffix])
    for detector, dname in DETECTORS.items():  # spread over the three YOLOv8n-trained seeds
        values = [100 * metrics[detector][n]["attack_success_rate"] for n in ("yolo_s48", "yolo_s1", "yolo_s2")]
        macros[f"v{dname}YoloSeedsMin"] = f"{min(values):.1f}"
        macros[f"v{dname}YoloSeedsMax"] = f"{max(values):.1f}"
        macros[f"v{dname}YoloSeedsMean"] = f"{sum(values) / len(values):.1f}"
    (OUT / "patch_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")

    # Table 1: mAP clean / attacked / defended.
    rows = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrrrr}", r"\toprule",
        r"Target & Patch (type) & Clean & +JPEG & +blur & Gray sq. & Attacked & Atk+JPEG & Atk+blur" + end,
        r"\midrule",
    ]
    for detector, patch, tag in [("YOLOv8n", "yolo_s48", "white-box"), ("Faster R-CNN", "frcnn_s48", "white-box"),
                                 ("Faster R-CNN", "yolo_s48", "transfer"), ("YOLOv8n", "frcnn_s48", "transfer"),
                                 ("YOLOv8s", "yolo_s48", "transfer")]:
        by = metrics[detector]
        rows.append(f"{detector} & {LABELS[patch]} ({tag}) & {ap(by['clean'])} & {ap(by['clean_jpeg'])} & "
                    f"{ap(by['clean_blur'])} & {ap(by['gray_patch'])} & {ap(by[patch])} & {ap(by[patch + '+jpeg'])} & "
                    f"{ap(by[patch + '+blur'])}" + end)
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Person mAP (AP50--95, single class) on the INRIA test sample, clean, attacked and defended. The "
             r"patch is 20\% of the person-box diagonal. The defences are not adaptive. Gray square: same size and position "
             r"as the patch.}", r"\label{tab:map}", r"\end{table*}"]
    (OUT / "table_map.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Table 2: transferability (attack success rate).
    rows = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lccc}", r"\toprule",
            r"Patch $\backslash$ target & YOLOv8n & YOLOv8s & F-RCNN" + end, r"\midrule"]
    for name in ("yolo_s48", "yolo_s1", "yolo_s2", "yolo_person", "frcnn_s48"):
        rows.append(LABELS[name] + " & " + " & ".join(asr_ci(metrics[d][name]) for d in DETECTORS) + end)
    rows.append(r"\midrule")
    for label, key in (("Gray square", "gray_patch"), ("Random-noise square", "noise_patch")):
        rows.append(label + " & " + " & ".join(asr(metrics[d][key]) for d in DETECTORS) + end)
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Patch transferability: attack success rate in \% (95\% scene-bootstrap interval) on "
             r"people detected on the clean image. Diagonal-like cells (patch and detector from the same model) "
             r"are white-box; the rest are transfer.}", r"\label{tab:transfer}", r"\end{table}"]
    (OUT / "table_transfer.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Table 3: ablation (size sweep and defences), attack success rate.
    rows = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
            r"Patch & Target & 10\% & 15\% & 20\% & 30\% & +JPEG & +blur & tilt 30$^\circ$ & tilt 60$^\circ$" + end,
            r"\midrule"]
    for patch, short in (("yolo_s48", "YOLO"), ("frcnn_s48", "FRCNN")):
        for detector in DETECTORS:
            by = metrics[detector]
            keys = [patch + "@scale010", patch + "@scale015", patch, patch + "@scale030", patch + "+jpeg", patch + "+blur",
                    patch + "@tilt30", patch + "@tilt60"]
            rows.append(f"{short} & {detector} & " + " & ".join(asr(by[k]) for k in keys) + end)
    rows.append(r"\midrule")
    for detector in DETECTORS:
        by = metrics[detector]
        cells = [asr(by["gray_patch@scale010"]), asr(by["gray_patch@scale015"]), asr(by["gray_patch"]),
                 asr(by["gray_patch@scale030"])] + ["--"] * 4
        rows.append(f"Gray square & {detector} & " + " & ".join(cells) + end)
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Ablation. Attack success rate (\%) by patch side as a fraction of the box diagonal (patches were "
             r"trained at 20\%), at 20\% after JPEG or blur, and at 20\% after horizontal foreshortening by $\cos 30^\circ$ or "
             r"$\cos 60^\circ$ (a tilted patch).}", r"\label{tab:ablation}", r"\end{table*}"]
    (OUT / "table_ablation.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Table 4: viewing conditions (rotation, brightness), attack success rate.
    rows = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"Patch & Target & 20\% & rot 30$^\circ$ & rot 45$^\circ$ & dark & bright" + end, r"\midrule"]
    for patch, short, detector in (("yolo_s48", "YOLO", "YOLOv8n"), ("frcnn_s48", "F-RCNN", "Faster R-CNN"),
                                   ("yolo_s48", "YOLO", "Faster R-CNN"), ("frcnn_s48", "F-RCNN", "YOLOv8n")):
        by = metrics[detector]
        keys = [patch, patch + "@rot30", patch + "@rot45", patch + "@dark", patch + "@bright"]
        rows.append(f"{short} & {detector} & " + " & ".join(asr(by[k]) for k in keys) + end)
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{Viewing conditions. Attack success rate (\%) at 20\% size with the patch rotated in the image plane, "
             r"or with its pixel values scaled by 0.6 (dark) or 1.4 (bright).}", r"\label{tab:viewing}", r"\end{table}"]
    (OUT / "table_viewing.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Table 5: JPEG sweep with ordinary-occlusion control (mAP).
    rows = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"& \multicolumn{3}{c}{YOLOv8n (YOLO patch)} & \multicolumn{3}{c}{Faster R-CNN (F-RCNN patch)}" + end,
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Preprocessing & Clean & Gray sq. & Attacked & Clean & Gray sq. & Attacked" + end, r"\midrule"]
    sweep = [("None", "clean", "gray_patch", ""), ("JPEG 95", "clean_jpeg95", None, "+jpeg95"),
             ("JPEG 75", "clean_jpeg75", None, "+jpeg75"), ("JPEG 50", "clean_jpeg", "gray_patch+jpeg", "+jpeg"),
             ("Blur r=1.5", "clean_blur", "gray_patch+blur", "+blur")]
    for label, clean_key, gray_key, suffix in sweep:
        cells = []
        for detector, patch in (("YOLOv8n", "yolo_s48"), ("Faster R-CNN", "frcnn_s48")):
            by = metrics[detector]
            cells += [ap(by[clean_key]), ap(by[gray_key]) if gray_key else "--", ap(by[patch + suffix])]
        rows.append(label + " & " + " & ".join(cells) + end)
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{JPEG quality sweep and blur on the INRIA test sample (person mAP, \%). The gray square is the ordinary-occlusion "
             r"control under the same preprocessing. Quality 50 was fixed before testing; the sweep is a sensitivity "
             r"check on the test sample, not a selection.}", r"\label{tab:jpeg}", r"\end{table*}"]
    (OUT / "table_jpeg.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Figure: size sweep and person-size breakdown.
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), constrained_layout=True)
    sizes = [10, 15, 20, 30]
    colors = {"YOLOv8n": "#1f77b4", "YOLOv8s": "#2ca02c", "Faster R-CNN": "#d62728"}
    for axis, patch, title in ((axes[0], "yolo_s48", "YOLOv8n patch"), (axes[1], "frcnn_s48", "Faster R-CNN patch")):
        for detector, color in colors.items():
            keys = [patch + "@scale010", patch + "@scale015", patch, patch + "@scale030"]
            axis.plot(sizes, [100 * metrics[detector][k]["attack_success_rate"] for k in keys], marker="o", color=color,
                      label=detector)
        axis.set_title(title, fontsize=8)
        axis.set_xlabel("patch side, % of box diagonal", fontsize=7)
        axis.set_ylim(0, 100)
        axis.tick_params(labelsize=7)
    axes[0].set_ylabel("attack success rate, %", fontsize=7)
    axes[0].legend(fontsize=6, frameon=False)
    bins = ["small", "medium", "large"]
    width = 0.2
    pairs = [("YOLOv8n", "yolo_s48", "YOLO→n"), ("Faster R-CNN", "yolo_s48", "YOLO→F"),
             ("Faster R-CNN", "frcnn_s48", "F→F"), ("YOLOv8n", "frcnn_s48", "F→n")]
    for index, (detector, patch, label) in enumerate(pairs):
        axes[2].bar([i + (index - 1.5) * width for i in range(3)],
                    [100 * metrics[detector][patch]["asr_by_size"][b] for b in bins], width, label=label)
    axes[2].set_xticks(range(3), bins, fontsize=7)
    axes[2].set_title("by person height", fontsize=8)
    axes[2].set_ylim(0, 100)
    axes[2].tick_params(labelsize=7)
    axes[2].legend(fontsize=5.5, frameon=False, ncol=2)
    figure.savefig(OUT / "fig_ablation.pdf")
    shutil.copyfile(RESULTS / "final/examples.png", OUT / "patch_examples.png")
    shutil.copyfile(RESULTS / "patches/yolo_s48/patch.png", OUT / "patch_yolo.png")
    shutil.copyfile(RESULTS / "patches/frcnn_s48/patch.png", OUT / "patch_frcnn.png")
    print("Wrote report assets to", OUT)


if __name__ == "__main__":
    main()
