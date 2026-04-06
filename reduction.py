import os
import random

def reduce_folder(folder_path, keep_count=1000):
    files = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"Total in {folder_path}: {len(files)}")

    if len(files) <= keep_count:
        print("No need to reduce")
        return

    random.shuffle(files)
    to_delete = files[keep_count:]

    for file in to_delete:
        os.remove(os.path.join(folder_path, file))

    print(f"Kept {keep_count}, Deleted {len(to_delete)}")


# Run for both
reduce_folder("data/raw/train/real", 2000)
reduce_folder("data/raw/train/fake", 2000)