import os
import shutil

def flatten_folder(input_folder):
    count = 0

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                src = os.path.join(root, file)
                dst = os.path.join(input_folder, f"{count}_{file}")

                shutil.copy(src, dst)
                count += 1

    print(f"✅ Moved {count} images to {input_folder}")


# Run for real and fake
flatten_folder("data/raw/train/real")
flatten_folder("data/raw/train/fake")