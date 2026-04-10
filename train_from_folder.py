import cv2
import os
import json
import numpy as np

dataset_path = 'Dataset'
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

face_samples = []
ids = []

# To map string names to integer IDs (e.g. {1: "Gupta", 2: "Rohan"})
name_to_id = {}
current_id = 1

print("[INFO] Scanning Dataset folder...")
valid_images = [f for f in os.listdir(dataset_path) if f.endswith(('.jpg', '.png', '.jpeg', '.webp'))]

if not valid_images:
    print("[ERROR] No images found in the Dataset folder.")
    exit()

def get_id_for_name(name):
    global current_id
    for id_val, n in name_to_id.items():
        if n.lower() == name.lower():
            return id_val
    # If name not found, create new ID
    name_to_id[current_id] = name.capitalize()
    assigned_id = current_id
    current_id += 1
    return assigned_id

print("\n--- INSTRUCTIONS ---")
print("A window will pop up showing a face found in your images.")
print("Look at the terminal and type the name of the person (e.g., Gupta), then press Enter.")
print("If it's a bad picture or not a face, type 'skip' and press Enter.")
print("--------------------\n")

for image_name in valid_images:
    img_path = os.path.join(dataset_path, image_name)
    img = cv2.imread(img_path)
    if img is None: continue
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
    
    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        
        # Display the face
        display_img = img.copy()
        cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Resize for easier viewing
        h_d, w_d = display_img.shape[:2]
        cv2.imshow("Who is this?", cv2.resize(display_img, (w_d//2, h_d//2)))
        cv2.waitKey(1) # Refresh window
        
        # Ask for name
        name = input(f"Who is in this face? (type 'skip' to ignore) => ").strip()
        if name.lower() != 'skip' and name != '':
            person_id = get_id_for_name(name)
            face_samples.append(face_roi)
            ids.append(person_id)
            print(f" -> Assigned to {name.capitalize()} (ID: {person_id})")

cv2.destroyAllWindows()

if len(face_samples) > 0:
    print("\n[INFO] Training the facial recognition model...")
    recognizer.train(face_samples, np.array(ids))
    
    # Save the model
    recognizer.write('trainer.yml')
    
    # Save the names dictionary
    with open('names.json', 'w') as f:
        json.dump(name_to_id, f)
        
    print(f"\n[SUCCESS] Model trained with {len(np.unique(ids))} people! Saved as 'trainer.yml'")
    print("Names mapped:", name_to_id)
else:
    print("\n[ERROR] No valid faces were labeled. Cannot train model.")
