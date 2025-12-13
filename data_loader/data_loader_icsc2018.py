import os
import glob
import pickle
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from torchvision import transforms
from pathlib import Path
class PrepareISIC2018:
    """
    Preprocesses and caches the pre-split ISIC 2018 dataset into .npy files for fast loading.
    """
    def __init__(self, image_size, logger=None):
        self.print = logger.info if logger else print
        self.image_size = image_size
        self.npy_dir = os.path.join("./", "np")

    def __get_data_path(self):
        return {
            "x_support": f"{self.npy_dir}/X_support_{self.image_size}.npy",
            "y_support": f"{self.npy_dir}/Y_support_{self.image_size}.npy",
            "x_query": f"{self.npy_dir}/X_query_{self.image_size}.npy",
            "y_query": f"{self.npy_dir}/Y_query_{self.image_size}.npy",
            "query_ids": f"{self.npy_dir}/query_ids_{self.image_size}.pkl",
        }

    def is_data_existed(self):
        paths = self.__get_data_path()
        return all(os.path.isfile(p) for p in paths.values())

    def _process_folder(self, image_folder, mask_folder):
        """Helper to process a single folder (e.g., training or test)."""
        image_paths = sorted(glob.glob(os.path.join(image_folder, "*.jpg")))
        
        images = []
        masks = []
        ids = []

        resize_img = transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.BILINEAR)
        resize_msk = transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.NEAREST)

        for img_path in tqdm(image_paths, desc=f"Processing {os.path.basename(image_folder)}"):
            base_name = os.path.basename(img_path).replace('.jpg', '')
            mask_path = os.path.join(mask_folder, f"{base_name}_segmentation.png")
            
            # Process Image
            image = Image.open(img_path).convert("RGB")
            image_tensor = transforms.functional.to_tensor(image)
            image_resized = resize_img(image_tensor)
            images.append(image_resized.numpy())
            ids.append(base_name + '.jpg')

            # Process Mask
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")
            else: # If mask doesn't exist (e.g., in test set), create a blank one
                mask = Image.fromarray(np.zeros((image.height, image.width), dtype=np.uint8))
            
            mask_tensor = transforms.functional.to_tensor(mask)
            mask_resized = resize_msk(mask_tensor)
            masks.append(mask_resized.numpy())

        return np.array(images), np.array(masks), ids

    def prepare_data(self):
        paths = self.__get_data_path()
        Path(self.npy_dir).mkdir(exist_ok=True)

        # Process training folder for support set
        support_img_folder = 'data/ISIC2018_Task1-2_Training_Input'
        support_msk_folder = 'data/ISIC2018_Task1_Training_GroundTruth'
        x_support, y_support, _ = self._process_folder(support_img_folder, support_msk_folder)
        
        # Process test folder for query set
        query_img_folder = 'data/ISIC2018_Task1-2_Test_Input'
        query_msk_folder = 'data/ISIC2018_Task1_Test_GroundTruth'
        x_query, y_query, query_ids = self._process_folder(query_img_folder, query_msk_folder)

        self.print("Saving preprocessed data as .npy files...")
        np.save(paths["x_support"], x_support)
        np.save(paths["y_support"], y_support)
        np.save(paths["x_query"], x_query)
        np.save(paths["y_query"], y_query)
        with open(paths["query_ids"], 'wb') as f:
            pickle.dump(query_ids, f)
        
        self.print(f"Saved preprocessed files to {self.npy_dir}")

    def get_data(self):
        self.print("Checking for pre-saved ISIC2018 .npy files...")
        if not self.is_data_existed():
            self.print("No pre-saved files found. Starting data preparation...")
            self.prepare_data()
        
        self.print("Loading ISIC2018 from .npy files...")
        paths = self.__get_data_path()
        data = {key: np.load(path) for key, path in paths.items() if path.endswith('.npy')}
        with open(paths["query_ids"], 'rb') as f:
            data["query_ids"] = pickle.load(f)
            
        return data

class ISIC2018Dataset(torch.utils.data.Dataset):
    """Loads pre-processed NumPy arrays for ISIC 2018."""
    def __init__(self, images, masks, image_ids=None):
        self.images = torch.from_numpy(images)
        self.masks = torch.from_numpy(masks).long()
        self.image_ids = image_ids if image_ids else list(range(len(self.images)))
        
        self.normalize_transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]
        image_id = self.image_ids[idx]
        
        # The original image is needed for SAM predictor and visualization
        # We can reconstruct it by denormalizing the tensor before normalization
        original_image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))

        return {
            "image": image,
            "mask": mask,
            "id": image_id,
            "original_image": original_image,
        }

def load_isic2018_data(image_size=224):
    """
    Main function to load and split the pre-split ISIC 2018 dataset.
    """
    preparer = PrepareISIC2018(image_size=image_size)
    data = preparer.get_data()
    
    support_dataset = ISIC2018Dataset(images=data['x_support'], masks=data['y_support'])
    query_dataset = ISIC2018Dataset(images=data['x_query'], masks=data['y_query'], image_ids=data['query_ids'])
    
    print(f"Dataset loaded: {len(support_dataset)} support images, {len(query_dataset)} query images.")
    return support_dataset, query_dataset