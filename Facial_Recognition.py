import cv2
import json

# Load the Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the trained face recognizer model
recognizer = cv2.face.LBPHFaceRecognizer_create()
try:
    recognizer.read('trainer.yml')
except cv2.error:
    print("[ERROR] Could not load 'trainer.yml'. Make sure you run 'train_from_folder.py' first!")
    exit()

# Load the ID-to-Name dictionary generated during training
try:
    with open('names.json', 'r') as f:
        # JSON keys are always strings, so we will need to lookup by string
        name_to_id = json.load(f)
except FileNotFoundError:
    print("[ERROR] Could not load 'names.json'. Make sure you run 'train_from_folder.py' first!")
    exit()

# Open Webcam (using CAP_DSHOW for Windows reliability)
video_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("[INFO] Starting Facial Recognition System! Look at the camera... Press 'a' to exit.")

while True:
    ret, img = video_cap.read()
    if not ret: 
        break
    
    # Convert image to grayscale for the recognizer
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=8, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Crop the face from the grayscale image
        face_roi = gray[y:y+h, x:x+w]
        
        # Predict who the face belongs to
        # 'confidence' is distance from the learned model: lower is a better match (0 is perfect)
        id_, confidence = recognizer.predict(face_roi)
        
        # If the confidence is less than 100, we consider it a known face
        if confidence < 100:
            # Get the name from our json dictionary using the ID
            name = name_to_id.get(str(id_), "Unknown")
            # Calculate a percentage-like confidence score
            conf_str = f"  {round(100 - confidence)}%"
            color = (0, 255, 0) # Green box for known person
        else:
            name = "Unknown"
            conf_str = f"  {round(100 - confidence)}%"
            color = (0, 0, 255) # Red box for unknown
            
        # Draw bounding box and text
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, name, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(img, conf_str, (x+5, y+h-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 1)

    cv2.imshow("Facial Recognition Live", img)
    
    # Exit if 'a' or Escape is pressed
    k = cv2.waitKey(10) & 0xff
    if k == ord("a") or k == 27:
        break

video_cap.release()
cv2.destroyAllWindows()