from pathlib import Path
from config.dataset import (
    DATASET_PATH,
    PETA_SLUG_AKTOR_TARGET_RESMI,
    normalisasi_slug_identitas_aktor,
)
from utils.dataset_scanner import scan_images

def load_images(actor_folder_path):
    """Load image paths for a given actor folder."""
    return scan_images(actor_folder_path)

def load_actor(actor_folder_path):
    """Load actor data including folder path and image list if part of active 7-actor allowlist."""
    folder = Path(actor_folder_path)
    if not folder.exists():
        return None
    slug_bersih = normalisasi_slug_identitas_aktor(folder.name)
    nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI.get(slug_bersih)
    if nama_resmi is None:
        return None
    return {
        "actor_name": nama_resmi,
        "folder": folder,
        "images": load_images(folder)
    }

def load_dataset(dataset_path=DATASET_PATH):
    """Load all valid actor dataset structures strictly within the 7 target actors allowlist."""
    base = Path(dataset_path)
    dataset = {}
    if not base.exists():
        return dataset
        
    for folder in sorted(base.iterdir()):
        if folder.is_dir():
            actor_data = load_actor(folder)
            if actor_data is not None:
                dataset[folder.name] = actor_data
            
    return dataset
