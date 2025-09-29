import os
import csv

root_dir = r"D:\DP learning\Breast Cancer Detection\Dataset_BUSI_with_GT"
out_csv = r"D:\DP learning\Breast Cancer Detection\dataset.csv"

classes = {"benign":0, "malignant":1, "normal":2}

with open(out_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_name","label"])
    for cls, label in classes.items():
        folder = os.path.join(root_dir, cls)
        for fname in os.listdir(folder):
            if fname.endswith(".png") and "mask" not in fname:  # sirf image lo
                writer.writerow([os.path.join(cls, fname), label])
