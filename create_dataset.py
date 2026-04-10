import cv2
import os

# Path to the dataset folder
dataset_path = 'Dataset'

# Create Dataset folder if it doesn't exist
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Load the Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open the webcam
video_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Ask the user to assign a unique ID for this person (must be an integer, e.g., 1 for Person A, 2 for Person B)
face_id = input('\n Enter a user ID (e.g., 1, 2, 3) and press <Enter> ==>  ')

print("\n [INFO] Initializing face capture. Look at the camera and wait...")
count = 0

while True:
    ret, img = video_cap.read()
    if not ret:
        print("[ERROR] Could not read from webcam")
        break
        
    # Convert image to grayscale (required for OpenCV face recognition training)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=8, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Draw a rectangle around the face
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)     
        count += 1

        # Save the captured face into the datasets folder
        # We save it in a specific format: User.ID.count.jpg
        # Example: User.1.1.jpg, User.1.2.jpg, etc.
        file_name = f"{dataset_path}/User.{face_id}.{count}.jpg"
        
        # We only save the cropped face (y:y+h, x:x+w) because the recognizer only needs the face, not the background
        cv2.imwrite(file_name, gray[y:y+h, x:x+w])
        
        cv2.imshow('Face Capturing', img)

    # Press 'a' or Escape to stop, or wait until 50 images are captured
    k = cv2.waitKey(100) & 0xff
    if k == ord('a') or k == 27:
        break
    elif count >= 50: # Grab 50 faces
         break

print(f"\n [INFO] Successfully captured {count} faces for ID {face_id}. Cleaning up...")
video_cap.release()
cv2.destroyAllWindows()
