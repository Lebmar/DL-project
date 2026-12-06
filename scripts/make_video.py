"""Build the 8-10 minute presentation MP4 from frozen slides and narration."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT.parents[1] / "07_video"
PNG_DIR = VIDEO / "slides_png"
AUDIO_DIR = VIDEO / "audio"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SECONDS = 34
FPS = 25

NARRATION = [
    "This presentation reports a study of neural memory and interval calibration. The question is how a neural forecaster's scale response changes the effect of calibration memory after a volatility shock, at entry and during recovery, and whether the answer depends on the architecture and the calibration rule.",
    "There are two histories. The forecaster estimates today's scale from past returns. The calibrator converts past errors into a threshold. They need not have the same effective memory, so a shock can affect intervals through the scale issued now and through scores archived earlier.",
    "Related work has four lines: validity under dependence, time-series conformal prediction, adaptive memory such as ACI and strongly adaptive calibration, and neural uncertainty calibration. The closest prior work fixes both context and calibration window at two hundred fifty six and studies only the first step after a jump. The gap is a factorial crossing with entry and recovery separated.",
    "A frozen neural model maps the last a observations to a scale. The ninety percent interval half width is the current scale times a quantile of archived normalized scores. We cross current context a, archive context b, and calibration window W. Off diagonal combinations are diagnostic interventions, not deployable intervals.",
    "The design was preregistered. We trained a GRU and a causal dilated TCN on six datasets with ten seeds each. Tests use one hundred twenty eight paired paths, four event durations, four magnitudes, Gaussian, Student t and stochastic volatility innovations. An explicit correction note records one invalid earlier adaptive experiment.",
    "The estimand is a context by window interaction of event minus control interval score. It decomposes exactly into a current scale component and an archived denominator component. We report both decomposition orders and use crossed bootstrap over ten seeds and one hundred twenty eight paths within each of six datasets.",
    "A first-order view explains why the sign can change. The interval score derivative with respect to half width is two minus twenty times the miss indicator. At entry, coverage is about seventy three percent, so the weight on a wider interval is negative. In recovery it can be positive. The interaction is this weight times a rule-specific threshold response times a forecaster-specific memory separation. No universal sign follows from memory length alone.",
    "The first result is that the interaction is conditional on architecture and phase. For the GRU, sustained entry effects are negative in all six datasets, with a mean of minus zero point two four nine at duration one hundred twenty eight. For the TCN, entry is weak at long duration but reliable at short duration. Recovery is negative in four of six datasets for both. One step pulses are null.",
    "The second result concerns the pathways. In the GRU, the current scale component is negative at entry and turns positive during recovery, in all six datasets. The archive component stays negative in both phases. The net recovery effect is their partial cancellation. In the TCN the net recovery effect replicates, but the component split is unstable, so the clean reversal is architecture specific.",
    "The third result is about the calibration rule. The rolling quantile window gives a negative entry interaction, while ACI gain, SAOCP lifetime and two EWMA decay all have positive entry point estimates. Support is uneven: ACI and two EWMA are supported, SAOCP is near zero, and ACI flips negative in recovery. A larger ACI gain is faster adaptation, while a larger lifetime or decay is longer memory. The shared entry sign is therefore not a claim that longer memory is better.",
    "We also measured effective memory directly. A context sixteen GRU response vanishes after about seventeen lags, while context sixty four retains a small tail beyond lag thirty two. Across one hundred twenty fits, the memory separation predicts entry magnitude, with a Spearman correlation of minus zero point five four five. Nominal context is not the same as effective learned memory.",
    "Robustness checks show that the effect scales with shock magnitude and survives heavy tails and stochastic volatility for the GRU. Strong baselines were run on the same issued predictions. GARCH reduces entry cost and SAOCP reduces recovery cost, but these methods do not define the crossed estimand, so they cannot absorb the pathway effect by construction.",
    "On a sealed ECB holdout from October twelfth to December fourth, twenty twenty six, the interval score interaction is negative zero point zero three one, with a twenty day block confidence interval entirely below zero. The direction agrees with simulation, but the segment is short and the four currency series are correlated.",
    "The contribution is a bounded, rule-dependent diagnosis. The sign of the forecaster context effect depends on the calibration rule, not on memory length alone. The GRU shows a pathway reversal across phases while the archive pathway stays negative. Six dataset and ten seed replication, the corrected adaptive memory crossing, the effective memory link and the sealed ECB direction support it.",
    "We also derive a five-theorem decision theory of predictable calibration gates: a necessary and sufficient condition, a closed form Bayes optimal gate, a transfer bound, a sharp oracle inequality with a verified rate, and a matching minimax lower bound. Every theorem is verified numerically, and it explains why all seven preregistered rules behaved as observed. Limits remain: six datasets are six seeds of one generator, not six mechanisms; off diagonal cells are diagnostics; there is only forty days of real data; and no deployable new algorithm or coverage guarantee is claimed. Ethics: only synthetic returns and public aggregate exchange rates are used, and the intervals are not for trading or advice.",
    "The first reference slide lists the foundations: conformal validity under dependence, time-series conformal methods, adaptive online calibration and neural uncertainty calibration. Full bibliographic details are also in the report.",
    "The second reference slide lists neural conformal control, retrospective adjustment, adaptive scores, the closest volatility-correction paper, and the GARCH foundations. All artifacts are reproducible from the code repository. Thank you.",
]


def run(cmd, **kwargs):
    subprocess.run(cmd, check=True, **kwargs)


def main():
    VIDEO.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    pngs = sorted(PNG_DIR.glob("page-*.png"))
    if len(pngs) != len(NARRATION):
        raise SystemExit(f"Expected {len(NARRATION)} slide images, found {len(pngs)}")
    wavs = []
    for i, text in enumerate(NARRATION, start=1):
        aiff = AUDIO_DIR / f"narration_{i:02d}.aiff"
        wav = AUDIO_DIR / f"narration_{i:02d}.wav"
        run(["say", "-v", "Samantha", "-r", "155", "-o", str(aiff), text])
        run([FFMPEG, "-y", "-loglevel", "error", "-i", str(aiff),
             "-af", f"apad=pad_dur={SECONDS}", "-t", str(SECONDS),
             "-ac", "1", "-ar", "44100", str(wav)])
        wavs.append(wav)
    audio_list = AUDIO_DIR / "concat.txt"
    audio_list.write_text("".join(f"file '{p}'\n" for p in wavs), encoding="utf-8")
    narration = VIDEO / "narration.wav"
    run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(audio_list), "-c", "copy", str(narration)])

    image_list = VIDEO / "slides_concat.txt"
    lines = []
    for p in pngs:
        lines.append(f"file '{p}'\nduration {SECONDS}\n")
    lines.append(f"file '{pngs[-1]}'\n")
    image_list.write_text("".join(lines), encoding="utf-8")
    silent = VIDEO / "slides_silent.mp4"
    run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(image_list),
         "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
         "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", str(silent)])
    out = VIDEO / "presentation.mp4"
    run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(narration),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)])
    manifest = {"date": "2026-12-05", "slides": len(pngs), "seconds_per_slide": SECONDS,
                "total_seconds": len(pngs) * SECONDS,
                "voice": "Samantha", "resolution": "1920x1080", "fps": FPS,
                "output": str(out)}
    (VIDEO / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
