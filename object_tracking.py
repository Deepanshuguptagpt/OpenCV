import cv2

# Initialize the best general-purpose tracker in OpenCV (CSRT)
# Other options: cv2.TrackerKCF_create(), cv2.TrackerMOSSE_create()
tracker = cv2.TrackerCSRT_create()

# Open the webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("[INFO] Starting Object Tracking System...")
print("1. Look at the webcam window.")
print("2. DRAG your mouse over an object you want to track to draw a box.")
print("3. Press 'SPACE' or 'ENTER' to begin tracking that object.")

# Read the very first frame
ret, frame = cap.read()
if not ret:
    print("[ERROR] Cannot read from webcam.")
    exit()

# Let the user draw a bounding box over the object they want to track
# Press SPACE or ENTER once you drew the box
bbox = cv2.selectROI("Object Tracking", frame, fromCenter=False, showCrosshair=True)

# Initialize the tracker with the selected bounding box
tracker.init(frame, bbox)

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # Update the tracker with the new frame
    success, bbox = tracker.update(frame)
    
    # If tracking is successful, draw the box
    if success:
        # bbox is a tuple: (x, y, width, height)
        x, y, w, h = [int(v) for v in bbox]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Tracking", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display the coordinates (Center of the object)
        cx, cy = x + w//2, y + h//2
        cv2.putText(frame, f"X: {cx} Y: {cy}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        # If the object is lost (e.g. moved too fast or covered)
        cv2.putText(frame, "Lost Object", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    # Display frames per second (FPS)
    cv2.putText(frame, "Press 'a' or ESC to Exit", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Object Tracking", frame)
    
    # Exit if 'a' or Escape is pressed
    k = cv2.waitKey(10) & 0xff
    if k == ord('a') or k == 27:
        break

cap.release()
cv2.destroyAllWindows()
