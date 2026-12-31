"""Preprocess BrainTreebank recordings for the Neuroprobe tasks.

Each sub_<n>_trial<nnn>.h5 (microvolts, 2048 Hz) is high-pass filtered at 0.5 Hz and notch filtered at
60, 120 and 180 Hz, then written twice next to the input:
  sub_<n>_trial<nnn>_preprocessed_noclip.h5   not clipped; read with --neuroprobe_clip 1 (scripts/finetune_neuroprobe.sh)
  sub_<n>_trial<nnn>_preprocessed.h5          clipped to +-200 uV; read with --neuroprobe_clip 200

Usage: ROOT_DIR_BRAINTREEBANK=/your/path/to/BrainTreebank python preprocessing/preprocessing_for_neuroprobe.py
"""
import os

import h5py
import numpy as np
from mne.filter import filter_data, notch_filter

ORIG_SR = 2048
CLIP_UV = 200
FREQS_TO_NOTCH = [60, 120, 180]
# (subject, trial) pairs of the Neuroprobe Lite benchmark
LITE_LIST = [(1, 1), (1, 2), (2, 0), (2, 4), (3, 0), (3, 1), (4, 0), (4, 1), (7, 0), (7, 1), (10, 0), (10, 1)]


def filter_electrode(elec_data):
    filtered = filter_data(elec_data, sfreq=ORIG_SR, l_freq=0.5, h_freq=None, verbose=False)
    return notch_filter(filtered, Fs=ORIG_SR, freqs=FREQS_TO_NOTCH, verbose=False)


def preprocessing_and_save(root_dir, subject_id, trial_id):
    base = os.path.join(root_dir, f'sub_{subject_id}_trial{trial_id:03}')
    print(f"Processing subject {subject_id}, trial {trial_id}")
    with h5py.File(base + '.h5', 'r') as f, \
            h5py.File(base + '_preprocessed_noclip.h5', 'w') as f_noclip, \
            h5py.File(base + '_preprocessed.h5', 'w') as f_clip:
        noclip_group, clip_group = f_noclip.create_group('data'), f_clip.create_group('data')
        for elec_key in f['data'].keys():
            data = filter_electrode(f['data'][elec_key][:])
            noclip_group.create_dataset(elec_key, data=data, compression="gzip")
            clip_group.create_dataset(elec_key, data=np.clip(data, -CLIP_UV, CLIP_UV), compression="gzip")
    print(f"Saved {base}_preprocessed_noclip.h5 and {base}_preprocessed.h5")


if __name__ == '__main__':
    root_dir = os.environ['ROOT_DIR_BRAINTREEBANK']
    for subject_id, trial_id in LITE_LIST:
        preprocessing_and_save(root_dir, subject_id, trial_id)
