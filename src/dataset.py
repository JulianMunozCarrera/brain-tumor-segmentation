"""
dataset.py — BraTS Brain Tumor Segmentation Dataset
====================================================

This module handles loading brain MRI scans and their tumor segmentation masks.
It teaches PyTorch how to read a single patient's data so that the DataLoader
can serve up batches during training.

KEY CONCEPTS YOU'LL LEARN HERE:
    - PyTorch Dataset class (the foundation of any ML pipeline)
    - Working with medical imaging data (NIfTI format)
    - Data normalization (why and how)
    - Converting medical labels into training targets
    - Tensor operations (NumPy arrays → PyTorch tensors)
"""

import os
import glob
import numpy as np
import nibabel as nib  # NIfTI image reader — standard in neuroimaging
import torch
from torch.utils.data import Dataset, DataLoader

# ============================================================================
# WHAT'S HAPPENING WITH THE LABELS?
# ============================================================================
# The BraTS dataset labels each voxel (3D pixel) as:
#   0 = Background (normal brain tissue)
#   1 = Necrotic and Non-Enhancing Tumor core
#   2 = Peritumoral Edema (swelling around the tumor)
#   4 = GD-Enhancing Tumor (active tumor — lights up with contrast agent)
#
# Note: there's no label "3" — it's a quirk of the BraTS dataset.
#
# For training, we convert these into 3 BINARY CHANNELS, each answering
# a yes/no question for every voxel:
#
#   Channel 0: "Is this voxel part of the WHOLE TUMOR?"
#              (labels 1 + 2 + 4 = yes)
#
#   Channel 1: "Is this voxel part of the TUMOR CORE?"
#              (labels 1 + 4 = yes, edema excluded)
#
#   Channel 2: "Is this voxel ENHANCING TUMOR?"
#              (label 4 only = yes)
#
# WHY THIS HIERARCHY? Because it mirrors clinical thinking:
#   - Whole Tumor = total extent a surgeon needs to be aware of
#   - Tumor Core = what the surgeon actually tries to resect
#   - Enhancing Tumor = the most aggressive part, highest priority
# ============================================================================


class BraTSDataset(Dataset):
    """
    PyTorch Dataset for the BraTS Brain Tumor Segmentation Challenge.

    HOW PYTORCH DATASETS WORK:
    --------------------------
    You create a class that inherits from torch.utils.data.Dataset and
    implement exactly 2 methods:
        __len__()        → tells PyTorch how many samples you have
        __getitem__(idx) → tells PyTorch how to load sample number `idx`

    That's it. PyTorch's DataLoader then uses these to:
        - Shuffle the samples each epoch
        - Load them in batches (e.g., 4 patients at a time)
        - Use multiple CPU workers to load data in parallel
        - Keep the GPU fed with data while it's training

    Parameters:
    -----------
    root_dir : str
        Path to the BraTS data directory. Each patient should be in a
        subfolder like: root_dir/BraTS2021_00001/
    transform : callable, optional
        Data augmentation function (we'll build this later in transforms.py)
    slice_axis : int
        Which axis to slice along (0=sagittal, 1=coronal, 2=axial)
        Default is 2 (axial) — the most common view in clinical practice
    use_2d_slices : bool
        If True, returns individual 2D slices instead of full 3D volumes.
        This is easier to start with and uses less GPU memory.
    """

    def __init__(self, root_dir, transform=None, slice_axis=2, use_2d_slices=True):
        """
        The __init__ method runs ONCE when you create the dataset.
        It doesn't load any images yet — it just finds all the patient
        folders and builds a list of what's available.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.slice_axis = slice_axis
        self.use_2d_slices = use_2d_slices

        # Find all patient directories
        # glob.glob finds files/folders matching a pattern
        # The '*' means "any folder name" inside root_dir
        self.patient_dirs = sorted(glob.glob(os.path.join(root_dir, "*")))

        # Filter to only keep actual directories (skip any stray files)
        self.patient_dirs = [d for d in self.patient_dirs if os.path.isdir(d)]

        if len(self.patient_dirs) == 0:
            raise FileNotFoundError(
                f"No patient directories found in {root_dir}. "
                f"Make sure you've downloaded the BraTS dataset and placed it here."
            )

        print(f"Found {len(self.patient_dirs)} patients in {root_dir}")

        # If using 2D slices, we need to pre-compute an index mapping
        # so we know which patient and which slice number each index maps to
        if self.use_2d_slices:
            self._build_slice_index()

    def _build_slice_index(self):
        """
        Pre-compute a mapping from global index → (patient_index, slice_index).

        WHY DO WE NEED THIS?
        Each patient's MRI is a 3D volume (e.g., 240 x 240 x 155 voxels).
        If we're training on 2D slices, patient 0 contributes ~155 slices,
        patient 1 contributes ~155 slices, etc.

        So if someone asks for sample #200, we need to figure out:
        "That's patient 1, slice 45" (because patient 0 had 155 slices).

        This method builds that lookup table once, upfront.
        """
        self.slice_map = []  # Will hold tuples of (patient_idx, slice_idx)

        for patient_idx, patient_dir in enumerate(self.patient_dirs):
            # Peek at one file to get the volume dimensions
            # We don't load the full image — just read the header (fast!)
            nifti_files = glob.glob(os.path.join(patient_dir, "*.nii.gz"))
            if len(nifti_files) == 0:
                continue

            # nib.load reads NIfTI files; .shape gives dimensions without loading data
            header = nib.load(nifti_files[0])
            num_slices = header.shape[self.slice_axis]

            # Add an entry for each slice of this patient
            for slice_idx in range(num_slices):
                self.slice_map.append((patient_idx, slice_idx))

        print(f"Total 2D slices available: {len(self.slice_map)}")

    def __len__(self):
        """
        Returns the total number of samples in the dataset.
        PyTorch calls this to know how many batches make up one epoch.
        """
        if self.use_2d_slices:
            return len(self.slice_map)
        else:
            return len(self.patient_dirs)

    def __getitem__(self, idx):
        """
        Load and return a single sample.

        THIS IS THE CORE METHOD — PyTorch calls this every time it needs
        a training sample. Here's what happens:
            1. Figure out which patient (and which slice, if 2D)
            2. Load all 4 MRI modalities for that patient
            3. Load the segmentation mask (ground truth labels)
            4. Normalize the MRI intensities
            5. Convert labels into the 3-channel binary format
            6. Convert everything to PyTorch tensors
            7. Apply augmentation (if any)
            8. Return the input (MRI) and target (labels)

        Parameters:
        -----------
        idx : int
            Index of the sample to load. PyTorch provides this automatically.

        Returns:
        --------
        image : torch.Tensor
            Shape: (4, H, W) for 2D — the 4 MRI modalities stacked as channels
            Think of it like an RGB image but with 4 channels instead of 3
        mask : torch.Tensor
            Shape: (3, H, W) for 2D — the 3 binary tumor region channels
        """
        # Step 1: Figure out which patient and slice
        if self.use_2d_slices:
            patient_idx, slice_idx = self.slice_map[idx]
        else:
            patient_idx = idx
            slice_idx = None

        patient_dir = self.patient_dirs[patient_idx]
        patient_name = os.path.basename(patient_dir)

        # Step 2: Load all 4 MRI modalities
        # BraTS files follow naming convention: PatientID_modality.nii.gz
        modalities = self._load_modalities(patient_dir, patient_name)

        # Step 3: Load the segmentation mask
        mask = self._load_segmentation(patient_dir, patient_name)

        # Step 4: Extract slice if using 2D mode
        if self.use_2d_slices and slice_idx is not None:
            modalities = self._extract_slice(modalities, slice_idx)
            mask = self._extract_slice(mask, slice_idx)

        # Step 5: Normalize MRI intensities (explained in method below)
        modalities = self._normalize(modalities)

        # Step 6: Convert raw labels → 3 binary channels
        mask = self._convert_labels(mask)

        # Step 7: Convert NumPy arrays → PyTorch tensors
        # .float() makes them 32-bit floats (standard for neural networks)
        # .copy() prevents a NumPy/PyTorch memory sharing warning
        image = torch.from_numpy(modalities.copy()).float()
        mask = torch.from_numpy(mask.copy()).float()

        # Step 8: Apply augmentation if provided
        if self.transform:
            image, mask = self.transform(image, mask)

        return image, mask

    def _load_modalities(self, patient_dir, patient_name):
        """
        Load all 4 MRI modalities and stack them into a single array.

        WHAT ARE THESE MODALITIES?
        Each one is a different "view" of the same brain, highlighting
        different tissue properties:

            T1    — Basic structural scan. Good gray/white matter contrast.
            T1ce  — T1 with gadolinium contrast agent. Enhancing tumor
                    "lights up" because the blood-brain barrier is broken
                    there, letting the contrast agent leak into the tumor.
            T2    — Highlights water content. Edema appears bright.
            FLAIR — T2 but with CSF signal suppressed. Edema is bright
                    but ventricles are dark — makes perilesional edema
                    much easier to distinguish.

        Returns:
        --------
        np.ndarray of shape (4, H, W, D) — 4 modalities stacked along axis 0
        """
        # The suffixes used in BraTS file naming
        modality_suffixes = ["t1", "t1ce", "t2", "flair"]
        volumes = []

        for suffix in modality_suffixes:
            # Try common BraTS naming patterns
            # Different BraTS years use slightly different naming conventions
            possible_names = [
                os.path.join(patient_dir, f"{patient_name}_{suffix}.nii.gz"),
                os.path.join(patient_dir, f"{patient_name}-{suffix}.nii.gz"),
                # BraTS 2023+ sometimes uses different patterns
            ]

            loaded = False
            for filepath in possible_names:
                if os.path.exists(filepath):
                    # nib.load reads the NIfTI file
                    # .get_fdata() converts it to a NumPy array
                    volume = nib.load(filepath).get_fdata()
                    volumes.append(volume)
                    loaded = True
                    break

            if not loaded:
                # Try to find any file with this modality suffix
                matches = glob.glob(
                    os.path.join(patient_dir, f"*{suffix}*.nii.gz")
                )
                if matches:
                    volume = nib.load(matches[0]).get_fdata()
                    volumes.append(volume)
                else:
                    raise FileNotFoundError(
                        f"Could not find {suffix} modality for {patient_name} "
                        f"in {patient_dir}"
                    )

        # np.stack combines the 4 volumes along a new first axis
        # Result shape: (4, H, W, D) — e.g., (4, 240, 240, 155)
        return np.stack(volumes, axis=0)

    def _load_segmentation(self, patient_dir, patient_name):
        """
        Load the ground truth segmentation mask.

        This is the "answer key" that expert neuroradiologists created by
        manually labeling every voxel. Our model will learn to predict
        something as close to this as possible.

        Returns:
        --------
        np.ndarray of shape (H, W, D) with integer labels {0, 1, 2, 4}
        """
        possible_names = [
            os.path.join(patient_dir, f"{patient_name}_seg.nii.gz"),
            os.path.join(patient_dir, f"{patient_name}-seg.nii.gz"),
        ]

        for filepath in possible_names:
            if os.path.exists(filepath):
                return nib.load(filepath).get_fdata().astype(np.int64)

        # Fallback: search for any seg file
        matches = glob.glob(os.path.join(patient_dir, "*seg*.nii.gz"))
        if matches:
            return nib.load(matches[0]).get_fdata().astype(np.int64)

        raise FileNotFoundError(
            f"Could not find segmentation mask for {patient_name}"
        )

    def _extract_slice(self, volume, slice_idx):
        """
        Extract a 2D slice from a 3D (or 4D) volume.

        SLICE ORIENTATIONS IN NEUROIMAGING:
        - Axis 0 (sagittal): looking at the brain from the side
        - Axis 1 (coronal): looking at the brain from the front
        - Axis 2 (axial): looking at the brain from the top — most common
                           in clinical practice and what we default to

        Parameters:
        -----------
        volume : np.ndarray
            Shape (C, H, W, D) for modalities or (H, W, D) for mask
        slice_idx : int
            Which slice to extract along self.slice_axis
        """
        if volume.ndim == 4:
            # Modalities: shape (4, H, W, D) → (4, H, W)
            if self.slice_axis == 0:
                return volume[:, slice_idx, :, :]
            elif self.slice_axis == 1:
                return volume[:, :, slice_idx, :]
            else:  # axis == 2 (axial, default)
                return volume[:, :, :, slice_idx]
        else:
            # Mask: shape (H, W, D) → (H, W)
            if self.slice_axis == 0:
                return volume[slice_idx, :, :]
            elif self.slice_axis == 1:
                return volume[:, slice_idx, :]
            else:
                return volume[:, :, slice_idx]

    def _normalize(self, modalities):
        """
        Normalize MRI intensities to zero mean, unit variance.

        WHY NORMALIZE?
        MRI scanners don't have absolute intensity values like, say, a
        thermometer does. The same tissue can have intensity 500 on one
        scanner and 1500 on another. This is a well-known problem in MRI
        called "intensity non-standardization."

        By normalizing each modality to mean=0, std=1, we make the model
        robust to these scanner differences. We only normalize within
        the brain region (non-zero voxels) because the background is
        just air/padding and shouldn't influence the statistics.

        Parameters:
        -----------
        modalities : np.ndarray
            Shape (4, H, W) for 2D or (4, H, W, D) for 3D

        Returns:
        --------
        Normalized array with same shape
        """
        normalized = np.zeros_like(modalities, dtype=np.float32)

        for i in range(modalities.shape[0]):  # Loop over 4 modalities
            channel = modalities[i]

            # Create a mask of non-zero voxels (the actual brain, not background)
            brain_mask = channel > 0

            if brain_mask.sum() > 0:  # Make sure there are brain voxels
                brain_voxels = channel[brain_mask]
                mean = brain_voxels.mean()
                std = brain_voxels.std()

                # Avoid division by zero (std=0 means all values identical)
                if std > 0:
                    normalized[i] = (channel - mean) / std
                    # Keep background as 0
                    normalized[i][~brain_mask] = 0

        return normalized

    def _convert_labels(self, mask):
        """
        Convert BraTS integer labels into 3 binary channels.

        INPUT LABELS:
            0 = Background
            1 = Necrotic and Non-Enhancing Tumor (NCR/NET)
            2 = Peritumoral Edema (ED)
            4 = GD-Enhancing Tumor (ET)

        OUTPUT CHANNELS (each is binary: 0 or 1):
            Channel 0: Whole Tumor    = labels {1, 2, 4}
            Channel 1: Tumor Core     = labels {1, 4}
            Channel 2: Enhancing Tumor = label  {4}

        WHY THIS CONVERSION?
        This hierarchical structure reflects clinical sub-regions that
        neurosurgeons actually care about:

        - WHOLE TUMOR tells the surgeon the total extent of disease,
          including the edema zone where infiltrative cells may lurk.
        - TUMOR CORE is what the surgeon aims to resect — the solid
          tumor mass without the surrounding edema.
        - ENHANCING TUMOR marks the most metabolically active region,
          which is the highest priority for resection and correlates
          with the highest grade of malignancy.

        Parameters:
        -----------
        mask : np.ndarray
            Integer labels, shape (H, W) or (H, W, D)

        Returns:
        --------
        np.ndarray of shape (3, H, W) or (3, H, W, D) — binary channels
        """
        # Create 3 binary masks using NumPy boolean operations
        # np.isin checks "is this voxel's value in this set?"
        whole_tumor = np.isin(mask, [1, 2, 4]).astype(np.float32)     # WT
        tumor_core = np.isin(mask, [1, 4]).astype(np.float32)          # TC
        enhancing_tumor = (mask == 4).astype(np.float32)               # ET

        # Stack into a multi-channel array: shape becomes (3, H, W)
        return np.stack([whole_tumor, tumor_core, enhancing_tumor], axis=0)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_data_loaders(data_dir, batch_size=4, num_workers=2, val_split=0.2):
    """
    Create training and validation DataLoaders.

    WHAT'S A DATALOADER?
    The Dataset knows how to load one sample. The DataLoader wraps it and:
        - Groups samples into batches (e.g., 4 MRIs at a time)
        - Shuffles the order each epoch (prevents the model from memorizing order)
        - Uses multiple CPU threads to load data in parallel (num_workers)
        - Converts batches into GPU-ready tensors

    WHY TRAIN/VALIDATION SPLIT?
    We hold out ~20% of patients to evaluate the model on data it has
    NEVER seen during training. This tells us if the model is actually
    learning generalizable features vs. just memorizing the training data
    (a problem called "overfitting").

    Parameters:
    -----------
    data_dir : str
        Path to the BraTS data directory
    batch_size : int
        How many samples per batch. Larger = faster training but more
        GPU memory. 4 is a safe starting point for most GPUs.
    num_workers : int
        How many CPU processes load data in parallel. Usually 2-4.
    val_split : float
        Fraction of data to use for validation (0.2 = 20%)

    Returns:
    --------
    train_loader, val_loader : tuple of DataLoader objects
    """
    # Create the full dataset
    full_dataset = BraTSDataset(root_dir=data_dir, use_2d_slices=True)

    # Calculate split sizes
    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    # random_split creates two non-overlapping subsets
    # The generator ensures reproducibility — same split every time
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 42 = arbitrary fixed seed
    )

    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # Shuffle training data each epoch
        num_workers=num_workers,
        pin_memory=True,     # Speeds up CPU→GPU transfer
        drop_last=True,      # Drop incomplete final batch (avoids batch norm issues)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,       # No need to shuffle validation data
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


# ============================================================================
# TEST THE DATASET (runs when you execute this file directly)
# ============================================================================

if __name__ == "__main__":
    """
    This block only runs when you execute: python src/dataset.py
    It does NOT run when you import the module elsewhere.

    Use this to verify your data loading works before training.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Test BraTS dataset loading")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        help="Path to BraTS data directory"
    )
    parser.add_argument("--preprocess", action="store_true", help="Run preprocessing")
    args = parser.parse_args()

    print("=" * 60)
    print("TESTING BraTS DATASET LOADING")
    print("=" * 60)

    try:
        # Try to load the dataset
        dataset = BraTSDataset(root_dir=args.data_dir, use_2d_slices=True)

        # Load a single sample
        print(f"\nLoading sample 0...")
        image, mask = dataset[0]

        print(f"\n--- Sample Info ---")
        print(f"Image shape: {image.shape}")
        print(f"  → This means: {image.shape[0]} MRI modalities, "
              f"{image.shape[1]}x{image.shape[2]} pixels")
        print(f"Mask shape:  {mask.shape}")
        print(f"  → This means: {mask.shape[0]} tumor regions "
              f"(WT, TC, ET)")
        print(f"Image dtype: {image.dtype}")
        print(f"Mask dtype:  {mask.dtype}")
        print(f"Image value range: [{image.min():.3f}, {image.max():.3f}]")
        print(f"Mask unique values: {torch.unique(mask).tolist()}")

        # Check each tumor region
        for i, name in enumerate(["Whole Tumor", "Tumor Core", "Enhancing"]):
            region = mask[i]
            pct = (region.sum() / region.numel() * 100).item()
            print(f"  {name}: {pct:.2f}% of slice")

        print(f"\nDataset is working! Total samples: {len(dataset)}")

    except FileNotFoundError as e:
        print(f"\n⚠️  {e}")
        print(f"\nTo get started, you need to:")
        print(f"  1. Register at https://www.synapse.org/brats")
        print(f"  2. Download the BraTS training dataset")
        print(f"  3. Place patient folders in: {args.data_dir}/")
        print(f"  4. Run this script again")
