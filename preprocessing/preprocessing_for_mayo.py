import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy import signal
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

#fill in the mayo data directory and the test label path 
DATA_ROOT = os.environ.get("MAYO_DATA_ROOT", "mayo/data/dir")
TEST_LABEL_PATH = os.environ.get("MAYO_TEST_LABEL_PATH", "mayo/test/label/path")

TARGET_SAMPLING_RATE = 500 
HIGHPASS_FREQ = 0.3 
NOTCH_FREQ = 60 
CLIP_VALUE = 200
SEGMENTS_PER_WINDOW = 6 

OUTPUT_DIR = None
OVERLAP_SECONDS = 0 


def load_mat_file(filepath):
    mat_data = loadmat(filepath)
    data = mat_data['data'] 
    freq = mat_data['freq'].flatten()[0]  
    return data, freq


def apply_highpass_filter(data, sampling_rate, cutoff=HIGHPASS_FREQ):
    nyquist = sampling_rate / 2
    if cutoff >= nyquist:
        return data

    sos = signal.butter(4, cutoff, btype='high', fs=sampling_rate, output='sos')

    filtered_data = np.zeros_like(data)
    for i in range(data.shape[0]):
        filtered_data[i] = signal.sosfiltfilt(sos, data[i])

    return filtered_data


def apply_notch_filter(data, sampling_rate, notch_freq=NOTCH_FREQ):
    nyquist = sampling_rate / 2

    filtered_data = data.copy()

    for harmonic in range(1, 5):
        freq = notch_freq * harmonic
        if freq >= nyquist:
            break

        b, a = signal.iirnotch(freq, Q=30, fs=sampling_rate)

        for i in range(filtered_data.shape[0]):
            filtered_data[i] = signal.filtfilt(b, a, filtered_data[i])

    return filtered_data


def resample_data(data, original_rate, target_rate=TARGET_SAMPLING_RATE):
    if original_rate == target_rate:
        return data

    num_channels = data.shape[0]
    original_samples = data.shape[1]
    target_samples = int(original_samples * target_rate / original_rate)

    resampled_data = np.zeros((num_channels, target_samples))
    for i in range(num_channels):
        resampled_data[i] = signal.resample(data[i], target_samples)

    return resampled_data


def clip_amplitude(data, clip_value=CLIP_VALUE):
    return np.clip(data, -clip_value, clip_value)


def preprocess_single_file(filepath):
    data, freq = load_mat_file(filepath)

    data = apply_highpass_filter(data, freq, HIGHPASS_FREQ)
    data = apply_notch_filter(data, freq, NOTCH_FREQ)

    data = resample_data(data, freq, TARGET_SAMPLING_RATE)

    data = clip_amplitude(data, CLIP_VALUE)

    return data


def load_test_labels():
    df = pd.read_csv(TEST_LABEL_PATH, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    label_map = {}
    for _, row in df.iterrows():
        clip_name = str(row['clip']).strip()
        seizure = int(row['seizure'])
        # Convert -1 to 0
        label = 0 if seizure == -1 else 1
        label_map[clip_name] = label

    return label_map


def get_segment_number(filepath):
    import re
    match = re.search(r'_segment_(\d+)\.mat$', str(filepath))
    if match:
        return int(match.group(1))
    return 0


def get_patient_files(patient_dir):
    patient_path = Path(patient_dir)

    interictal_files = sorted(patient_path.glob("*_interictal_segment_*.mat"), key=get_segment_number)
    ictal_files = sorted(patient_path.glob("*_ictal_segment_*.mat"), key=get_segment_number)
    test_files = sorted(patient_path.glob("*_test_segment_*.mat"), key=get_segment_number)

    return {
        'interictal': interictal_files,
        'ictal': ictal_files,
        'test': test_files
    }


def concatenate_segments(data_list, labels_list, segments_per_window=SEGMENTS_PER_WINDOW, overlap_seconds=0):
    n_segments = len(data_list)

    if overlap_seconds == 0:
        stride = segments_per_window
    else:
        stride = segments_per_window - overlap_seconds
        if stride <= 0:
            raise ValueError(f"Overlap ({overlap_seconds}s) must be less than window size ({segments_per_window}s)")

    n_windows = (n_segments - segments_per_window) // stride + 1

    if n_windows <= 0:
        return np.array([]), np.array([])

    concatenated_data = []
    window_labels = []

    for i in range(n_windows):
        start_idx = i * stride
        end_idx = start_idx + segments_per_window

        if end_idx > n_segments:
            break

        window_segments = data_list[start_idx:end_idx]
        concatenated = np.concatenate(window_segments, axis=1) 
        concatenated_data.append(concatenated)

        window_label = int(np.any(np.array(labels_list[start_idx:end_idx]) == 1))
        window_labels.append(window_label)

    if len(concatenated_data) == 0:
        return np.array([]), np.array([])

    concatenated_data = np.stack(concatenated_data, axis=0)
    window_labels = np.array(window_labels)

    return concatenated_data, window_labels


def process_patient(patient_id, test_label_map):
    patient_dir = os.path.join(DATA_ROOT, patient_id)
    files = get_patient_files(patient_dir)

    print(f"\n{'='*60}")
    print(f"Processing {patient_id}")
    print(f"  Interictal: {len(files['interictal'])} files")
    print(f"  Ictal: {len(files['ictal'])} files")
    print(f"  Test: {len(files['test'])} files")
    print(f"{'='*60}")


    interictal_data_list = []
    interictal_labels_list = []

    print(f"Processing interictal segments...")
    for filepath in tqdm(files['interictal'], desc="Interictal"):
        data = preprocess_single_file(filepath)
        interictal_data_list.append(data)
        interictal_labels_list.append(0)

    overlap_str = f"overlap={OVERLAP_SECONDS}s" if OVERLAP_SECONDS > 0 else "non-overlapping"
    print(f"Concatenating {len(interictal_data_list)} interictal segments into {SEGMENTS_PER_WINDOW}-second windows ({overlap_str})...")
    interictal_data, interictal_labels = concatenate_segments(interictal_data_list, interictal_labels_list,
                                                                SEGMENTS_PER_WINDOW, OVERLAP_SECONDS)
    print(f"  Interictal: {len(interictal_data_list)} segments → {len(interictal_data)} windows")

    ictal_data_list = []
    ictal_labels_list = []

    print(f"Processing ictal segments...")
    for filepath in tqdm(files['ictal'], desc="Ictal"):
        data = preprocess_single_file(filepath)
        ictal_data_list.append(data)
        ictal_labels_list.append(1)

    print(f"Concatenating {len(ictal_data_list)} ictal segments into {SEGMENTS_PER_WINDOW}-second windows ({overlap_str})...")
    ictal_data, ictal_labels = concatenate_segments(ictal_data_list, ictal_labels_list,
                                                      SEGMENTS_PER_WINDOW, OVERLAP_SECONDS)
    print(f"  Ictal: {len(ictal_data_list)} segments → {len(ictal_data)} windows")

    if len(interictal_data) > 0 and len(ictal_data) > 0:
        train_data = np.concatenate([interictal_data, ictal_data], axis=0)
        train_labels = np.concatenate([interictal_labels, ictal_labels], axis=0)
    elif len(interictal_data) > 0:
        train_data = interictal_data
        train_labels = interictal_labels
    elif len(ictal_data) > 0:
        train_data = ictal_data
        train_labels = ictal_labels
    else:
        train_data = np.array([])
        train_labels = np.array([])

    print(f"  Total train windows: {len(train_data)}")

    test_data_list = []
    test_labels_list = []

    print(f"Processing test segments...")
    for filepath in tqdm(files['test'], desc="Test"):
        data = preprocess_single_file(filepath)
        test_data_list.append(data)

        filename = filepath.name  
        if filename in test_label_map:
            test_labels_list.append(test_label_map[filename])
        else:
            print(f"  Warning: No label found for {filename}")
            test_labels_list.append(-1)  

    print(f"Concatenating {len(test_data_list)} test segments into {SEGMENTS_PER_WINDOW}-second windows ({overlap_str})...")
    test_data, test_labels = concatenate_segments(test_data_list, test_labels_list,
                                                    SEGMENTS_PER_WINDOW, OVERLAP_SECONDS)

    print(f"  Original: {len(test_data_list)} segments")
    print(f"  After concatenation: {len(test_data)} windows")

    print(f"\nSaving {patient_id} data...")

    np.save(os.path.join(OUTPUT_DIR, f"{patient_id}_train_data.npy"), train_data)
    np.save(os.path.join(OUTPUT_DIR, f"{patient_id}_train_labels.npy"), train_labels)
    np.save(os.path.join(OUTPUT_DIR, f"{patient_id}_test_data.npy"), test_data)
    np.save(os.path.join(OUTPUT_DIR, f"{patient_id}_test_labels.npy"), test_labels)

    print(f"\n{patient_id} Summary:")
    print(f"  Train data shape: {train_data.shape}")
    print(f"  Train labels shape: {train_labels.shape}")
    print(f"  Train class distribution: 0={np.sum(train_labels==0)}, 1={np.sum(train_labels==1)}")
    print(f"  Test data shape: {test_data.shape}")
    print(f"  Test labels shape: {test_labels.shape}")
    print(f"  Test class distribution: 0={np.sum(test_labels==0)}, 1={np.sum(test_labels==1)}")

    return {
        'patient_id': patient_id,
        'train_shape': train_data.shape,
        'train_labels_dist': {'0': int(np.sum(train_labels==0)), '1': int(np.sum(train_labels==1))},
        'test_shape': test_data.shape,
        'test_labels_dist': {'0': int(np.sum(test_labels==0)), '1': int(np.sum(test_labels==1))}
    }


def main():
    """Main preprocessing pipeline."""
    global OUTPUT_DIR, OVERLAP_SECONDS

    parser = argparse.ArgumentParser(
        description='Mayo Seizure Detection Dataset Preprocessing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Non-overlapping (default)
  python mayo_preprocess_seizure.py --output_dir /path/to/output

  # 1-second overlapping
  python mayo_preprocess_seizure.py --output_dir /path/to/output --overlap 1

  # 5-second overlapping
  python mayo_preprocess_seizure.py --output_dir /path/to/output --overlap 5
        """
    )
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for preprocessed data')
    parser.add_argument('--overlap', type=int, default=0,
                        help='Overlap in seconds between windows (default: 0 = non-overlapping). '
                             'Must be less than window size (6 seconds).')

    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    OVERLAP_SECONDS = args.overlap

    if OVERLAP_SECONDS < 0:
        print(f"Error: Overlap must be non-negative (got {OVERLAP_SECONDS})")
        sys.exit(1)
    if OVERLAP_SECONDS >= SEGMENTS_PER_WINDOW:
        print(f"Error: Overlap ({OVERLAP_SECONDS}s) must be less than window size ({SEGMENTS_PER_WINDOW}s)")
        sys.exit(1)

    print("Mayo Seizure Detection Dataset Preprocessing")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"\nPreprocessing parameters:")
    print(f"  Target sampling rate: {TARGET_SAMPLING_RATE} Hz")
    print(f"  Highpass filter: {HIGHPASS_FREQ} Hz")
    print(f"  Notch filter: {NOTCH_FREQ} Hz (+ harmonics)")
    print(f"  Amplitude clipping: [-{CLIP_VALUE}, {CLIP_VALUE}]")
    print(f"  Segments per window: {SEGMENTS_PER_WINDOW} ({SEGMENTS_PER_WINDOW} seconds total)")
    if OVERLAP_SECONDS > 0:
        print(f"  Overlap: {OVERLAP_SECONDS} seconds (stride: {SEGMENTS_PER_WINDOW - OVERLAP_SECONDS} seconds)")
    else:
        print(f"  Overlap: None (non-overlapping)")
    print(f"  Window labeling: 1 if any segment is seizure, 0 if all are non-seizure")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\nLoading test labels...")
    test_label_map = load_test_labels()
    print(f"  Loaded {len(test_label_map)} test labels")

    patient_dirs = sorted(Path(DATA_ROOT).glob("Patient_*"))
    print(f"\nFound {len(patient_dirs)} patients")

    all_summaries = []
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        summary = process_patient(patient_id, test_label_map)
        all_summaries.append(summary)

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)

    for summary in all_summaries:
        print(f"\n{summary['patient_id']}:")
        print(f"  Train: {summary['train_shape']} - Class 0: {summary['train_labels_dist']['0']}, Class 1: {summary['train_labels_dist']['1']}")
        print(f"  Test: {summary['test_shape']} - Class 0: {summary['test_labels_dist']['0']}, Class 1: {summary['test_labels_dist']['1']}")

    print(f"\nAll preprocessed data saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()