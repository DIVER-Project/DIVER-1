# DIVER-1
Electrophysiology (iEEG + EEG) foundation model.

(Organized by @juliaaayun66)

- Paper: [arXiv:2512.19097](https://arxiv.org/abs/2512.19097)
- This repository has the finetuning code and the pretrained encoders. The pretraining pipeline is not included.
- Other DIVER projects, including DIVER-1.5 (ICLR 2027), are in the [DIVER-Project](https://github.com/DIVER-Project) organization.

## WEIGHTS

Two pretrained encoders are released. Pick the one that matches your data:

| Model name | File | Pretrained on | Patch | Width × depth | Params | Example use | braindecode / Hugging Face |
|---|---|---|---|---|---|---|---|
| **DIVER-1-0.1s-Tiny** | `ieeg_pretrained_weights.pt` | iEEG only | 0.1 s (`--patch_size 50`) | 256 × 12 | 12.7M | iEEG tasks (Neuroprobe) | [braindecode/DIVER-1-0.1s-tiny](https://huggingface.co/braindecode/DIVER-1-0.1s-tiny) |
| **DIVER-1-1s-Small (iEEG+EEG)** | `i_eeg_pretrained_weights.pt` | iEEG + scalp EEG | 1 s (`--patch_size 500`) | 512 × 12 | 50.6M | scalp EEG tasks (FACED, PhysioNet-MI, MentalArithmetic) | [braindecode/DIVER-1-1s-small](https://huggingface.co/braindecode/DIVER-1-1s-small) |

**Reporting results:** the variants differ in patch length, width and pretraining data, so please name the variant you used (e.g. "DIVER-1-0.1s-Tiny") in your text and tables, not just "DIVER-1".

SHA-256:
- `ieeg_pretrained_weights.pt`: `b812093779fb5cf1b76e18f8307df4136b67b008b6cd94c6be75fa286a87864c`
- `i_eeg_pretrained_weights.pt`: `dbfa48289989475a52719b1bcb868e62a82877120ac8272ca7dab772e407b891`

### Download
- **Option 1 (recommended): Google Drive.** [DIVER-1_Weights folder](https://drive.google.com/drive/folders/1Wmv36jifjE0Jj6noGOFFsqRzK-4xnj1b?usp=share_link). Put both files in `./weights/`.
- **Option 2: braindecode (Hugging Face).** Both encoders are ported to braindecode (2.0 and later) as `braindecode.models.DIVER1`. This is the quickest way to use DIVER-1 in your own pipeline:
  ```python
  from braindecode.models import DIVER1

  model = DIVER1.from_pretrained(
      "braindecode/DIVER-1-0.1s-tiny",   # or "braindecode/DIVER-1-1s-small"
      chs_info=raw.info["chs"],          # channel names, types and positions
      n_times=500,                       # a multiple of the patch length
      n_outputs=2,
  )
  ```
  These files hold the encoder only. The classification head is newly initialised and needs finetuning.
- **Option 3: Git LFS.** The `.pt` files in `./weights/` are LFS pointers. If `git lfs pull` fails, use Option 1.

### 1 s iEEG-only weights
The 1 s iEEG-only model from the paper is not in this release yet. If you need it, please open an issue.

## SETUP
```bash
conda create --name my-env-name --file requirements.txt
conda activate my-env-name
```

## PREPROCESSING
- We use our own preprocessing for the downstream datasets, so please use the scripts in `./preprocessing/` with this model.
- Standard electrode positions come from [FieldTrip's standard_1005.elc](https://github.com/fieldtrip/fieldtrip/blob/master/template/electrode/standard_1005.elc).

## MODEL
- DIVER model: `models/diver.py`
- Finetuning model: `models/finetune_model.py`

## FINETUNE
- Example scripts in `./scripts/`: Neuroprobe, FACED, PhysioNet-MI, MentalArithmetic. Set `--datasets_dir` and `--model_dir` in each script before running.
- The model flags must match the checkpoint:

  | Checkpoint | `--width` | `--depth` | `--patch_size` | Other flags |
  |---|---|---|---|---|
  | `ieeg_pretrained_weights.pt` | 256 | 12 | 50 | `--mup_weights True --deepspeed_pth_format True` |
  | `i_eeg_pretrained_weights.pt` | 512 | 12 | 500 | `--mup_weights True --deepspeed_pth_format True` |

- For Neuroprobe, clone [insight-neuro/neuroprobe](https://github.com/insight-neuro/neuroprobe) and add its path at the top of `./datasets/datasets_loaders.py`:
  ```python
  import sys
  module_path = "/your/path/to/neuroprobe"
  if module_path not in sys.path:
      sys.path.append(module_path)
  import neuroprobe
  ```

## NOTE
- The models were trained with muP, so attention is scaled by `1/d_model`, not `1/sqrt(d_model)`. `--mup_weights True` in the example scripts does this. In braindecode, `mup_attention=True` is the default; keep it on.
