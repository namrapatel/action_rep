# action_rep

Train an **end-effector policy** on the YAM bimanual dataset (recorded in absolute joint angles)
and compare **action representations**: the frame (absolute vs delta-from-current-pose) crossed with
the rotation encoding (6d, quaternion, euler, axis-angle, svd9), plus a joint baseline. One ACT-lite
policy is trained per representation, changing only the action target, and every prediction is
decoded back to a common per-arm EEF pose so translation (m) and rotation (deg) errors are
comparable. See `action_representations.pdf` for the findings.

## Setup

Python 3.10+ and the dependencies in `requirements.txt`. Either:

```bash
# conda
conda create -n action_rep python=3.10 -y && conda activate action_rep
pip install -r requirements.txt
```

```bash
# uv
uv venv --python 3.10 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Set the dataset and cache paths in `config.yaml` (`data.root`, `data.cache_dir`). Training uses a
CUDA GPU if one is available, otherwise CPU. Runs log to Weights & Biases: set `wandb.entity` and
`wandb.project` in config and log in with `wandb login`. Training works with `wandb.entity` left
null (logs to your default entity), but `eval_final.py` and `plots.py` read runs back by entity, so
they need it set.

Decode the camera videos once into a uint8 frame memmap (training reads that, not the mp4s):

```bash
python precompute.py
```

## Running

Everything is driven by `config.yaml`; override any field on the command line with dotted keys.

```bash
# train one representation (name + group set the wandb run)
python train.py rep.frame=delta rep.rot=6d wandb.name=eef_del_6d wandb.group=rep_ablation

# full-test eval of every run's best.pt in the common EEF metric -> plots/final_eval.json
python eval_final.py

# regenerate all figures (fetches wandb history + final_eval.json)
python plots.py
```

`mechanism.py` and `differentiate.py` produce the extra analysis figures.

## Files

| file | what it does |
|---|---|
| `action_representations.pdf` | the writeup: representations compared, results, and which is best. |
| `config.yaml` | all knobs (data paths, rep, model, train). Single source of truth. |
| `precompute.py` | decode camera videos to per-split/cam uint8 frame memmaps (run once). |
| `data.py` | dataset: load parquet, batched FK to poses, build per-rep target, normalize. |
| `fk.py` | YAM forward kinematics, joints to EEF pose per arm (EEF = `link_6`). |
| `reps.py` | representation transforms: joints/poses to target, and decode to common SE(3). |
| `rotations.py` | rotation encodings (6d, quat, euler, aa, svd9) and geodesic distance. |
| `model.py` | ACT-lite policy: shared ResNet18 over cameras + state, transformer, optional CVAE. |
| `train.py` | training loop; logs test/train MSE and translation/rotation error to wandb. |
| `eval_final.py` | full-test eval of each run's `best.pt` in the common EEF metric. |
| `plots.py` | training curves + headline bars from wandb history and `final_eval.json`. |
| `mechanism.py` | target-spread analysis (why delta wins: lower-variance target). |
| `differentiate.py` | per-pose failure-mode plots (euler gimbal, delta's low-motion advantage). |

`assets/yam.urdf` is the robot model. Figures are written to `plots/`.
