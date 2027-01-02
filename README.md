# DIVER-1
EPHYS FOUNDATION MODEL 

(Organized by @juliaaayun66)

Paper arxiv [link](https://arxiv.org/pdf/2512.19097)

## SETUP
- Before finetuning, set the following requirements. 
```bash
conda env create --name my-env-name --file environment.yml
conda activate my-env-name
```
## PREPROCESSING
- We have implemented our own preprocessing methods for the downsteam task datasets, therefore to utilize our model, use our preprocessing files. 
- Standard elc files for preprocessing are from https://github.com/fieldtrip/fieldtrip/blob/master/template/electrode/standard_1005.elc

## MODEL
- DIVER model: models/diver.py
- Finetuning model: models/finetune_model.py

## FINETUNE 
- Example scripts are currently implemented on the following downstream tasks; Neuroprobe, MAYO, FACED, Physionet-MI, MentalArithmetic.
- For Neuroprobe downstream tasks you need three things besides this repository:
  1. A Neuroprobe checkout that supports the `DIVER_preprocess` option of `BrainTreebankSubject`
     https://github.com/DIVER-Project/neuroprobe (our fork; the upstream repository does not have this option).
     Point to it with `export NEUROPROBE_PATH=/your/path/to/neuroprobe`.
  2. BrainTreebank data preprocessed with `preprocessing/preprocessing_for_neuroprobe.py`, in the folder named by
     `export ROOT_DIR_BRAINTREEBANK=/your/path/to/BrainTreebank`. It writes an unclipped file (`--neuroprobe_clip 1`, used by
     `scripts/finetune_neuroprobe.sh`) and a file clipped to ±200 µV (`--neuroprobe_clip 200`).
  3. The BrainTreebank electrode localization files (`localization/sub_<n>/depth-wm.csv`):
     `export BTB_LOCALIZATION_DIR=/your/path/to/BrainTreebank/localization`.
- For MAYO (seizure detection), download the clips and test labels of the
  [UPenn and Mayo Clinic seizure detection challenge](https://www.kaggle.com/c/seizure-detection), then:
  ```bash
  export MAYO_DATA_ROOT=/your/path/to/clips              # contains Patient_1 ... Patient_8
  export MAYO_TEST_LABEL_PATH=/your/path/to/test_labels.csv
  python preprocessing/preprocessing_for_mayo.py --output_dir /your/path/to/preprocessed/mayo --overlap 5
  ```
  This joins the 1 s clips into 6 s windows (1 s stride). A window is labelled seizure if any of its clips is.
  Set `--datasets_dir` in `scripts/finetune_mayo.sh` to the output folder. The script finetunes the 1 s iEEG model
  (`ieeg_1s_pretrained_weights.pt`).
  **Train/test split:** as in the paper, we train on the clips of the challenge's *test* set and test on the clips of its
  *training* set. This is the default (`--mayo_split paper`); `--mayo_split challenge` gives the challenge's own split, whose
  scores are not comparable with the paper's. With the default split, this code gives a mean test AUROC of 0.967 ± 0.008
  (SEM over 8 patients × 3 seeds; DIVER-1-1s Tiny, full finetuning, 50 epochs); the paper reports 0.961 ± 0.011.

## WEIGHTS

There are three models: a **0.1 s** and a **1 s** iEEG model (the two in the paper), and a larger 1 s model trained on iEEG and scalp EEG.
Download them from [Hugging Face](https://huggingface.co/DIVER-Project/DIVER-1) into `./weights/`:
```bash
huggingface-cli download DIVER-Project/DIVER-1 --local-dir ./weights
```

`ieeg_pretrained_weights.pt` and `i_eeg_pretrained_weights.pt` are also on
[Google Drive](https://drive.google.com/drive/folders/1Wmv36jifjE0Jj6noGOFFsqRzK-4xnj1b?usp=share_link).

| File | Model | Pretraining | `--width` | `--patch_size` | Paper (arXiv 2512.19097 v3) |
|---|---|---|---|---|---|
| `ieeg_pretrained_weights.pt` | DIVER-1-0.1s (Tiny, 12.72M) | iEEG only, 32 epochs | 256 | 50 | DIVER-1-0.1s in Tables 11 and 12 |
| `ieeg_1s_pretrained_weights.pt` | DIVER-1-1s (Tiny, 13.03M) | iEEG only, 32 epochs | 256 | 500 | DIVER-1-1s in Tables 11 and 12 |
| `i_eeg_pretrained_weights.pt` | 1 s model (Small, 51.36M) | iEEG and scalp EEG jointly, 16 epochs | 512 | 500 | not reported in the paper; for the EEG example scripts |

A braindecode port also exists. [braindecode](https://github.com/braindecode/braindecode) has a port of the encoder (`braindecode.models.DIVER1`) with converted
copies of two of these files on the Hugging Face Hub: [braindecode/DIVER-1-0.1s-tiny](https://huggingface.co/braindecode/DIVER-1-0.1s-tiny)
(from `ieeg_pretrained_weights.pt`) and [braindecode/DIVER-1-1s-small](https://huggingface.co/braindecode/DIVER-1-1s-small)
(from `i_eeg_pretrained_weights.pt`). The port keeps the muP attention scaling (`mup_attention=True`) and, unlike this code,
turns attention dropout off in evaluation. It is maintained by the braindecode developers, not by us.

sha256:
- `ieeg_pretrained_weights.pt`: `b812093779fb5cf1b76e18f8307df4136b67b008b6cd94c6be75fa286a87864c`
- `ieeg_1s_pretrained_weights.pt`: `5d76ce06ca1d862e8d0303cb6a04885098c7e1d5bda7fa2c524fa79c7ce6b499`
- `i_eeg_pretrained_weights.pt`: `dbfa48289989475a52719b1bcb868e62a82877120ac8272ca7dab772e407b891`

## NOTE
- When using the models, please use the `mup` mode such that the attention is scaled by `d_model`, not its square root.
- Note: attention dropout (0.1) in the encoder stays active in evaluation mode, as it did for the results in the paper, so
  evaluation metrics vary slightly from one evaluation to the next.