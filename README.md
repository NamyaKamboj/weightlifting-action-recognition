# Skeleton-Based Weightlifting Action Recognition Under Real-World Corruption

CMPT 742 final project 
(Namya Kamboj)

## About Project

ST-GCN trained on Fit3D weightlifting skeletons, with a small GRU-based refiner
that tries to clean up corrupted inputs before classification. Built to study
what happens when pose tracking fails in real-world conditions (dropped frames,
noisy joints), the kind of thing you'd see on competition footage but never in
a lab dataset.

There's also a Streamlit app with two modes: one for classifying Fit3D skeleton
JSONs, one for demonstrating MediaPipe pose extraction on raw video.

## Results

Baseline (300 epochs, 3 seeds, test split = s09/s10/s11, 84 samples):

| Seed | Val Acc | Test Acc |
|------|---------|----------|
| 0    | 67.9%   | 64.3%    |
| 1    | 71.4%   | 61.9%    |
| 2    | 71.4%   | 61.9%    |
| Mean | 70.2%   | 62.7% ± 1.1% |

Corruption ablation (50% frame drop + σ=0.15 joint noise):

| Condition | Acc | Delta |
|-----------|-----|-------|
| (a) Clean | 62.7% | — |
| (b) Corrupted | 50.8% | −11.9 pp |
| (c) Corrupted + refiner | 59.1% | +8.3 pp |

So corruption knocks ~12 points off, and the refiner gets back about 70% of that.
Not perfect, but it works, and the refined condition is also more stable across
seeds (std dropped from 4.1 to 1.1).

Quick note on the training: I initially trained at 80 epochs and got ~52% test.
Reran at 300 epochs and got 62.7%. Turns out the model was just undertrained.
Worth mentioning because the original ablation numbers from the 80-epoch model
told a different story (corruption hit harder, refiner helped more, because the
baseline was so much worse).

## Demo

```bash
streamlit run app.py
```

Two modes in the sidebar:

**Skeleton JSON**: upload a Fit3D-format skeleton JSON. You get three predictions
side by side: (a) clean, (b) corrupted, (c) corrupted + refiner. There's a
severity slider and an "Apply refiner" toggle. Sample file at
assets/sample_skeleton.json: it's a squat, and the model predicts squat at
85.6% confidence.

**Video demo**: plays a pre-rendered MediaPipe overlay on a raw weightlifting
video. The pose extractor works fine (you can see the skeleton tracking the
athlete). The classifier doesn't transfer well to MediaPipe output though, see
"Known issues" below.

## Repo Layout (Key Files)
| Path | Description |
| --- | --- |
| `app.py` | Streamlit demo |
| `src/train.py` | ST-GCN training |
| `src/refine.py` | Refiner training |
| `src/eval_ablation.py` | Three-condition ablation runner |
| `src/data/corruption.py` | Frame dropping + joint noise |
| `src/data/extract_mediapipe.py` | MediaPipe pose extraction (Tasks API) |
| `src/data/mediapipe_to_fit3d.py` | Remap 33 → 25 joints |
| `src/data/overlay_mediapipe_on_video.py` | Draw skeleton on video |
| `src/models/stgcn.py`, `graph.py`, `tgcn.py` | Model + graph definitions |
| `checkpoints/` | Trained weights (`.pth`) |
| `results/` | JSON result files |
| `assets/` | Demo sample, figures, overlay video |


## Setup
Tested on Python 3.11 + PyTorch 2.x with CUDA 12.4, on an RTX 2000 Ada (Lab GPU)
```bash
pip install -r requirements.txt
```
MediaPipe needs to be at least 0.10.15 (uses the new Tasks API). The legacy `solutions.pose` API was removed in recent versions, so older code that uses `mp.solutions` won't work anymore.

## Data
Fit3D Dataset is not included (available at https://fit3d.imar.ro/ and convert):
```bash
python -m src.data.convert_fit3d
```
Split I used (from the public training partition, since the official test set has no public annotations):
- Train: s03, s04, s05, s07 (112 samples)
- Val: s08 (28 samples)
- Test: s09, s10, s11 (84 samples)
28 classes total (warmup exercises excluded).

## Training
```bash
python -m src.train --epochs 300 --batch_size 8 --lr 1e-3 --seed 0
python -m src.refine --epochs 80 --seed 0 --drop_ratio 0.5 --noise_sigma 0.15
python -m src.eval_ablation --drop_ratio 0.5 --noise_sigma 0.15
```

## Known Issues and Limitations
Video classification doesn't work. The pose extraction does, but the ST-GCN classifier predicts garbage on MediaPipe skeletons (something like `walk_the_box` at 100% confidence regardless of what the athlete is doing). This is a domain gap: Fit3D uses 3D root-centered coordinates from motion capture; MediaPipe outputs 2D image-space coordinates from a single camera. Fixing this would require fine-tuning on MediaPipe-extracted data, which I didn't have. Documented
as future work.

**Small training set.** 4 samples per class. The confusion matrix shows 12 of 28 classes hit 3/3, but some get systematically confused, deadlift vs barbell_shrug (both upright standing with a barbell), clean_and_press vs a few other compound lifts. More data would help.

**Interpolation-based frame dropping was a bust.** My first version used
np.interp to fill dropped frames. It reconstructed smooth motion so perfectly that corruption had zero effect on accuracy. Switched to zero-padding, which actually simulates tracker failure. Took me a while to catch, but the ablation became meaningful after that.

**Fit3D test set has no public annotations.** Official evaluation requires
uploading to a challenge server with a 3-day turnaround. Not feasible for a class project, so I held out 3 subjects from the training partition as a pseudo-test set.

## Figures
If you want to see what the corruption actually looks like, `assets/fig_corruption_visual.png` has clean vs corrupted skeletons side by side. Confusion matrix is at `assets/fig_confusion.png`. Animation of one rep is `assets/fig_animation.gif`.

Video overlay is `assets/test_lift_overlay.mp4` (MediaPipe tracking a real lift).

## References
[1] Wang, Q., Zhang, K., & Asghar, M. A. (2022). Skeleton-Based ST-GCN for human action recognition with extended skeleton graph and partitioning strategy. IEEE Access, 10, 41403–41410. https://doi.org/10.1109/access.2022.3164711  
[2] Fit3D | Fit3D Dataset. (n.d.). https://fit3d.imar.ro/fit3d  
[3] Yan, S., Xiong, Y., & Lin, D. (2018). Spatial Temporal Graph convolutional networks for Skeleton-Based action recognition. Proceedings of the AAAI Conference on Artificial 
Intelligence, 32(1). https://doi.org/10.1609/aaai.v32i1.12328 
[4] Shi, J., Yin, Y., & Wei, M. (2026). A Dual-branch Temporal Refiner with Hybrid Gating for Robust Skeleton Action Recognition. 5th International Conference on Electronics, Integrated Circuits and Communication Technology (EICCT), Chengdu, China, 2026, 1014
1017. https://doi.org/10.1109/eicct69950.2026.11564654  
[5] Shao, D., Shi, M., & Liu, L. (2025). FineTEC: Fine-Grained Action Recognition under temporal corruption via skeleton decomposition and sequence completion. arXiv (Cornell University). https://doi.org/10.48550/arxiv.2512.25067  
[6] Christian, E., Sasikumar, N., Bhansali, J., & Tiglao, N. (2026). BARPATH: a computer vision pipeline for robust kinematic analysis and technique critique in weightlifting. International Conference on Smart Applications, Communications and Networking (SmartNets), 1–6. https://doi.org/10.1109/smartnets69662.2026.11604678 

## Notes
- Fit3D is subject to its own license (see their site). Not redistributed here.
- MediaPipe is Apache 2.0.
- Course: CMPT 742, SFU, Fall 2026. Instructor: Ali Mahdavi Amiri.