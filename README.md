# NeRF Data Preprocessing

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square)
![3DMM](https://img.shields.io/badge/3DMM-Face%20Tracking-539BF5?style=flat-square)
![CoTracker](https://img.shields.io/badge/CoTracker-Keypoint%20Tracking-2EA44F?style=flat-square)

An audiovisual and facial geometry data preprocessing pipeline for talking-head Neural Radiance Fields (NeRF) training and rendering. Given an input video, the pipeline extracts synchronized audio/mel features, parses semantic facial/torso regions, detects landmarks and dense keypoints, and fits 3D Morphable Model (3DMM) parameters with bundle adjustment to produce `transforms.json` and aligned training frames.

---

## Research Context

Modular 10-stage audiovisual and 3D facial geometry preprocessing pipeline supporting speech-driven talking-head NeRF and 3D Gaussian Splatting training (used alongside [Hybrid-3DGS](https://github.com/christopherohit/Hybrid-3DGS), *MAPR 2026*).

| Stage Group | Modules | Output Artifacts |
| :--- | :--- | :--- |
| **Audio & Mel Embeddings** | `wav2mel.py`, `extract_audio_visual.py` | `aud.wav`, mel-spectrograms, audiovisual features |
| **Semantic Parsing** | `face_parsing/` (BiSeNet, `79999_iter.pth`) | `parsing/`, `torso_imgs/`, `gt_imgs/`, `face_mask/` |
| **Landmarks & Dense Tracking** | MediaPipe FaceLandmarker, `cotracker/` | 68-point landmarks, filtered dense facial keypoints |
| **3DMM Fitting & Calibration** | `face_tracking/` (BFM), `bundle_adjustment.py` | 3DMM shape/expression/pose parameters, `transforms.json` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Input Video (.mp4)"] --> B["process.py (Orchestrator)"]
    B --> C["Audio & Mel Features<br/>(wav2mel.py, extract_audio_visual.py)"]
    B --> D["Frame Extraction & BiSeNet Parsing<br/>(face_parsing/)"]
    B --> E["Facial Landmarks & Dense Tracking<br/>(MediaPipe, cotracker/)"]
    D --> F["Torso, Background & GT Masks"]
    E --> G["3DMM Face Tracking & Bundle Adjustment<br/>(face_tracking/, bundle_adjustment.py)"]
    C --> H["NeRF-Ready Dataset<br/>(aud.wav, parsed masks, transforms.json)"]
    F --> H
    G --> H
```

---

## Repository Structure

```text
nerf_data_preprocessing/
├── process.py                  # Main multi-stage preprocessing CLI (--task 1..10 or -1 for all)
├── extract_audio_visual.py     # AudioEncoder & audiovisual convolutional feature extraction
├── wav2mel.py                  # Audio-to-mel-spectrogram conversion utilities
├── wav2mel_hparams.py          # Hyperparameters for mel-spectrogram computation
├── bundle_adjustment.py        # 3D spatial keypoint & camera pose optimization via PyTorch
├── cotracker/                  # Dense point tracking & keypoint filtering (CoTracker)
│   ├── cotracker/              # CoTracker models, datasets, evaluation, and utilities
│   ├── checkpoints/            # Model checkpoint directory
│   └── track_and_filter_keypoints.py
├── face_parsing/               # BiSeNet semantic segmentation for face, torso & background
│   ├── model.py                # BiSeNet architecture
│   ├── resnet.py               # ResNet backbone
│   ├── test.py                 # Inference script generating parsing masks
│   └── 79999_iter.pth          # Pretrained face parsing checkpoint
└── face_tracking/              # 3DMM Basel Face Model (BFM) fitting & camera pose tracking
    ├── face_tracker.py         # Per-frame 3DMM expression, pose & focal length fitting
    ├── facemodel.py            # 3DMM face model wrapper
    ├── convert_BFM.py          # BFM model conversion utility
    ├── data_loader.py          # Landmark/image data loader
    ├── geo_transform.py        # Geometric projection & transforms
    ├── render_3dmm.py          # 3DMM mesh rendering
    ├── render_land.py          # Landmark rendering
    ├── util.py                 # Camera projection & helper functions
    └── 3DMM/                   # 3DMM model assets
```

---

## Key Modules

- **`process.py`**: End-to-end preprocessing runner supporting modular step execution via `--task`.
- **`extract_audio_visual.py` & `wav2mel.py`**: Extracts raw audio (`aud.wav`), mel-spectrograms, and neural audio embeddings for speech-driven synthesis.
- **`face_parsing/`**: Uses BiSeNet (`79999_iter.pth`) to segment face, hair, torso, and background regions into `parsing/`, `torso_imgs/`, `gt_imgs/`, and `face_mask/`.
- **`face_tracking/` & `bundle_adjustment.py`**: Optimizes 3DMM shape/expression/Euler pose parameters and 3D spatial keypoint correspondences using PyTorch gradient-based optimization, exporting camera transforms to `transforms.json`.
- **`cotracker/`**: Tracks and filters dense facial keypoints across video frames using CoTracker.

---

## Usage

Run the full preprocessing pipeline or individual stages with `process.py`:

```bash
# Run all preprocessing stages (--task -1)
python process.py --path /path/to/video.mp4 --task -1 --resolution 512

# Enable MediaPipe FaceLandmarker for 68-point landmark extraction
python process.py --path /path/to/video.mp4 --task -1 --resolution 512 --is_use_mediapipe
```

### Task Stages (`--task`)

| Task ID | Stage | Output / Module |
| :---: | :--- | :--- |
| `1` | Extract audio from video | `aud.wav` |
| `2` | Extract audio features | Audio embeddings / mel features |
| `3` | Extract video frames | `ori_imgs/` |
| `4` | Semantic face parsing | `parsing/` (`face_parsing/`) |
| `5` | Extract background image | Background reference |
| `6` | Extract torso & ground-truth images | `torso_imgs/`, `gt_imgs/` |
| `7` | Extract facial landmarks | Landmarks (with optional `--is_use_mediapipe`) |
| `8` | 3DMM face tracking | Tracked pose & parameters (`face_tracking/`) |
| `9` | Save camera & scene metadata | `transforms.json` |
| `10` | Extract blendshapes | Blendshape coefficients |

---

## Related Publication & Citation

Part of the data preparation workflow for our MAPR 2026 audio-driven head synthesis study ([Hybrid-3DGS](https://github.com/christopherohit/Hybrid-3DGS)):

```bibtex
@inproceedings{huynh2026integrating,
  title={Integrating Temporal Supervision and Self-Attention for Audio-Driven Head Synthesis},
  author={Huynh, Nhan-Trong and Tran, Nguyen N. D. and Huynh, Tuan-Anh and Nguyen, Hien D.},
  booktitle={2026 International Conference on Multimedia Analysis and Pattern Recognition (MAPR)},
  year={2026},
  month={aug}
}
```
