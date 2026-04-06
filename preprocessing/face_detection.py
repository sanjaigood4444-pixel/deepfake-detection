import cv2
import os

# Load Haarcascade model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_and_crop_faces(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        img_path = os.path.join(input_folder, file)
        image = cv2.imread(img_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for i, (x, y, w, h) in enumerate(faces):
            face = image[y:y+h, x:x+w]
            face = cv2.resize(face, (224, 224))

            filename = os.path.join(output_folder, f"{file}_face_{i}.jpg")
            cv2.imwrite(filename, face)

    print(f"✅ Faces saved in {output_folder}")