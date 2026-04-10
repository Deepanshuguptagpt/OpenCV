import cv2
import numpy as np

# Open the webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("[INFO] Starting Multi-Color Detection System...")
print("Searching for: Red, Orange, Yellow, Green, Blue, and Purple")
print("Press 'a' or ESC to exit.")

# Define our color dictionary with HSV ranges and BGR drawing colors
colors_data = {
    "Red": {
        # Red usually wraps around the Hue cylinder (0-10 and 170-180)
        "ranges": [(np.array([0, 120, 70]), np.array([10, 255, 255])),
                   (np.array([170, 120, 70]), np.array([180, 255, 255]))],
        "bgr": (0, 0, 255) # Red box
    },
    "Orange": {
        "ranges": [(np.array([11, 120, 70]), np.array([19, 255, 255]))],
        "bgr": (0, 165, 255) # Orange box
    },
    "Yellow": {
        "ranges": [(np.array([20, 120, 70]), np.array([35, 255, 255]))],
        "bgr": (0, 255, 255) # Yellow box
    },
    "Green": {
        "ranges": [(np.array([36, 100, 70]), np.array([89, 255, 255]))],
        "bgr": (0, 255, 0) # Green box
    },
    "Blue": {
        "ranges": [(np.array([90, 100, 70]), np.array([140, 255, 255]))],
        "bgr": (255, 0, 0) # Blue box
    },
    "Purple": {
        "ranges": [(np.array([141, 100, 70]), np.array([169, 255, 255]))],
        "bgr": (255, 0, 255) # Purple box
    }
}

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # 1. Convert frame to HSV
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 2. Add some slight blurring to reduce noise before checking colors
    hsv_frame = cv2.GaussianBlur(hsv_frame, (5, 5), 0)

    # 3. Loop through every color in our dictionary
    for color_name, data in colors_data.items():
        # Because Red has two ranges, we combine masks if there are multiple ranges
        final_mask = None
        for lower, upper in data["ranges"]:
            mask = cv2.inRange(hsv_frame, lower, upper)
            if final_mask is None:
                final_mask = mask
            else:
                final_mask = cv2.bitwise_or(final_mask, mask)
        
        # Clean up the mask slightly
        kernel = np.ones((5, 5), np.uint8)
        final_mask = cv2.erode(final_mask, kernel, iterations=1)
        final_mask = cv2.dilate(final_mask, kernel, iterations=1)

        # 4. Find Contours for this specific color
        contours, _ = cv2.findContours(final_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # 5. Draw bounding boxes
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Area threshold to ignore small background specks
            if area > 1500:
                x, y, w, h = cv2.boundingRect(contour)
                box_color = data["bgr"]
                
                # Draw the rectangle with the color corresponding to the detected object
                cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 3)
                
                # Put the color name text
                cv2.putText(frame, color_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
                
                # Draw a dot in the exact center
                cx, cy = x + w // 2, y + h // 2
                cv2.circle(frame, (cx, cy), 5, box_color, -1)

    # Show the normal video feed with all colors tracked simultaneously
    cv2.imshow("Multi-Color Detection", frame)
    
    # Exit if 'a' or Escape is pressed
    k = cv2.waitKey(10) & 0xff
    if k == ord('a') or k == 27:
        break

cap.release()
cv2.destroyAllWindows()
