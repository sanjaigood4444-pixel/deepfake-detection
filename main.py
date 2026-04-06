from preprocessing.face_detection import detect_and_crop_faces
from preprocessing.fft_transform import generate_fft_images

splits = ["train", "val", "test"]

for split in splits:
    print(f"\n🔄 Processing {split} dataset...")

    input_real = f"data/raw/{split}/real"
    input_fake = f"data/raw/{split}/fake"

    face_real = f"data/processed/{split}/faces/real"
    face_fake = f"data/processed/{split}/faces/fake"

    fft_real = f"data/processed/{split}/fft/real"
    fft_fake = f"data/processed/{split}/fft/fake"

    # Step 1: Face Detection
    detect_and_crop_faces(input_real, face_real)
    detect_and_crop_faces(input_fake, face_fake)

    # Step 2: FFT Generation
    generate_fft_images(face_real, fft_real)
    generate_fft_images(face_fake, fft_fake)

print("\n✅ Preprocessing Completed!")