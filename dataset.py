import os
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class BreastCancerDataset(Dataset):
    def __init__(self, csv_file, img_dir="", transform=None, use_mask=False):
        """
        csv_file: CSV file jisme image_path aur label columns hone chahiye
        img_dir : Agar csv me sirf filename ho to yaha dataset ka root folder do
        use_mask: agar True ho to _mask.png try karega load karne ke liye
        """
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
        ])
        self.use_mask = use_mask

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # agar csv me full path already ho to direct use karo
        img_path = row['image_name']

        # agar sirf filename hai to dataset folder ke saath join karo
        if self.img_dir and not os.path.isabs(img_path):
            img_path = os.path.join(self.img_dir, img_path)

        label = int(row['label'])

        # Image load
        image = Image.open(img_path).convert("RGB")

        # Optional mask load
        mask = None
        if self.use_mask:
            mask_path = img_path.replace(".png", "_mask.png")
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert("L")  # single channel

        # Transform
        if self.transform:
            image = self.transform(image)
            if mask:
                mask = self.transform(mask)

        if self.use_mask:
            return image, label, mask
        else:
            return image, label
