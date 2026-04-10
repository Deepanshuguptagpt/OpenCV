import cv2
import numpy as np
import math

def main():
    cap = cv2.VideoCapture(0)
    
    print("Starting webcam... Press 'q' in the window to quit.")
    print("Please place your hand inside the green square.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame horizontally for selfie view
        frame = cv2.flip(frame, 1)
        
        # Define a Region of Interest (ROI) where the user must place their hand
        roi_top, roi_bottom, roi_left, roi_right = 50, 350, 350, 600
        cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)
        roi = frame[roi_top:roi_bottom, roi_left:roi_right]
        
        # Convert ROI to HSV color space for skin detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Define range of skin color in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create a mask to isolate the skin color
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations to reduce noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=3)
        mask = cv2.GaussianBlur(mask, (5, 5), 100)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        finger_count = 0
        
        try:
            if len(contours) > 0:
                # Find the largest contour (assumed to be the hand)
                cnt = max(contours, key=cv2.contourArea)
                
                # We need a decent area to consider it a hand
                if cv2.contourArea(cnt) > 2000:
                    # Find convex hull for drawing, and for defects
                    hull_pts = cv2.convexHull(cnt)
                    hull_indices = cv2.convexHull(cnt, returnPoints=False)
                    
                    # Draw contour and hull
                    cv2.drawContours(roi, [cnt], -1, (0, 255, 0), 0)
                    cv2.drawContours(roi, [hull_pts], -1, (255, 0, 0), 0)
                    
                    # Find convexity defects
                    defects = cv2.convexityDefects(cnt, hull_indices)
                    
                    if defects is not None:
                        count_defects = 0
                        
                        for i in range(defects.shape[0]):
                            s, e, f, d = defects[i, 0]
                            
                            start = tuple(cnt[s][0])
                            end = tuple(cnt[e][0])
                            far = tuple(cnt[f][0])
                            
                            # Using cosine rule to find the angle between fingers
                            a = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                            b = math.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                            c = math.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                            
                            angle = math.acos((b**2 + c**2 - a**2) / (2*b*c)) * 57
                            
                            # Ignore angles > 90 (not a valid finger split) and noise
                            if angle <= 90 and d > 30:
                                count_defects += 1
                                cv2.circle(roi, far, 5, [0, 0, 255], -1)
                        
                        if count_defects > 0:
                            # 1 defect = 2 fingers, 2 defects = 3 fingers, etc.
                            finger_count = count_defects + 1
                        else:
                            # Decide between 1 finger and 0 fingers using the bounding box
                            x, y, w, h = cv2.boundingRect(cnt)
                            if h > w * 1.5:  # Taller than it is wide -> 1 finger usually
                                finger_count = 1
                            else:            # Looks like a fist -> 0 fingers
                                finger_count = 0
        except Exception:
            pass
            
        # Display the result
        cv2.putText(frame, f'Fingers: {finger_count}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imshow('Mask (Skin Detection)', mask)
        cv2.imshow('Finger Counter', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()