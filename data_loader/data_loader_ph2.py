import os
import glob
import pickle
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from torchvision import transforms
from pathlib import Path

class PreparePH2Dataset:
    """
    Preprocesses and caches the PH2 dataset into .npy files for fast loading.
    Assumes a structure with 'trainx' for images and 'trainy' for masks.
    """
    def __init__(self, data_dir, image_size, logger=None):
        self.print = logger.info if logger else print
        self.data_dir = data_dir
        self.image_size = image_size
        self.npy_dir = os.path.join(self.data_dir, "np_ph2")

    def __get_data_path(self):
        return {
            "x_all": f"{self.npy_dir}/X_all_{self.image_size}.npy",
            "y_all": f"{self.npy_dir}/Y_all_{self.image_size}.npy",
            "all_ids": f"{self.npy_dir}/all_ids_{self.image_size}.pkl",
        }

    def is_data_existed(self):
        paths = self.__get_data_path()
        return all(os.path.isfile(p) for p in paths.values())

    def prepare_data(self):
        paths = self.__get_data_path()
        Path(self.npy_dir).mkdir(exist_ok=True)

        image_folder = os.path.join(self.data_dir, "trainx")
        mask_folder = os.path.join(self.data_dir, "trainy")
        
        image_paths = sorted(glob.glob(os.path.join(image_folder, "*.bmp")))
        
        images = []
        masks = []
        ids = []

        resize_img = transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.BILINEAR)
        resize_msk = transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.NEAREST)

        for img_path in tqdm(image_paths, desc="Preprocessing PH2 Dataset"):
            base_name = os.path.basename(img_path).replace('.bmp', '')
            # PH2 masks often have a "_lesion" suffix
            mask_path = os.path.join(mask_folder, f"{base_name}_lesion.bmp")
            
            # Process Image
            image = Image.open(img_path).convert("RGB")
            image_tensor = transforms.functional.to_tensor(image)
            image_resized = resize_img(image_tensor)
            images.append(image_resized.numpy())
            ids.append(base_name + '.bmp')

            # Process Mask
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")
            else: 
                mask = Image.fromarray(np.zeros((image.height, image.width), dtype=np.uint8))
            
            mask_tensor = transforms.functional.to_tensor(mask)
            mask_resized = resize_msk(mask_tensor)
            masks.append(mask_resized.numpy())

        x_all = np.array(images)
        y_all = np.array(masks)

        self.print("Saving preprocessed data as .npy files...")
        np.save(paths["x_all"], x_all)
        np.save(paths["y_all"], y_all)
        with open(paths["all_ids"], 'wb') as f:
            pickle.dump(ids, f)
        
        self.print(f"Saved preprocessed files to {self.npy_dir}")

    def get_data(self):
        self.print(f"Checking for pre-saved PH2 .npy files in {self.npy_dir}...")
        if not self.is_data_existed():
            self.print("No pre-saved files found. Starting data preparation...")
            self.prepare_data()
        
        self.print("Loading PH2 dataset from .npy files...")
        paths = self.__get_data_path()
        data = {key: np.load(path) for key, path in paths.items() if path.endswith('.npy')}
        with open(paths["all_ids"], 'rb') as f:
            data["all_ids"] = pickle.load(f)
            
        return data

class PH2Dataset(torch.utils.data.Dataset):
    """Loads pre-processed NumPy arrays for the PH2 dataset."""
    def __init__(self, images, masks, image_ids):
        self.images = torch.from_numpy(images)
        self.masks = torch.from_numpy(masks).long()
        self.image_ids = image_ids
        
        self.normalize_transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]
        image_id = self.image_ids[idx]
        
        original_image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))

        return {
            "image": self.normalize_transform(image),
            "mask": mask,
            "id": image_id,
            "original_image": original_image,
        }

def load_ph2_data(image_size=224, support_size=100, query_size=100):
    """
    Main function to load and split the PH2 dataset.
    """
    preparer = PreparePH2Dataset(data_dir='data/ph2_dataset', image_size=image_size)
    data = preparer.get_data()
    
    full_dataset = PH2Dataset(images=data['x_all'], masks=data['y_all'], image_ids=data['all_ids'])
    
    if len(full_dataset) < support_size + query_size:
        raise ValueError("Not enough images in the dataset for the requested split.")

    # Use a fixed, non-random split for reproducibility
    indices = list(range(len(full_dataset)))
    
    support_dataset = torch.utils.data.Subset(full_dataset, indices[:support_size])
    query_dataset = torch.utils.data.Subset(full_dataset, indices[support_size : support_size + query_size])
    
    print(f"Dataset loaded: {len(support_dataset)} support images, {len(query_dataset)} query images.")
    return support_dataset, query_dataset