# import libraries of python OpenCV    
import cv2  
   
# import Numpy by alias name np  
import numpy as np  
   
# capture frames from a camera   
cap = cv2.VideoCapture(0)  

# Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open video stream or file")
    exit()

# loop runs if capturing has been initialized   
while (True):  
   
    # reads frames from a camera   
    ret, frame = cap.read()  

    # Break the loop if frame not read successfully
    if not ret:
        print("Error: Could not read frame.")
        break
   
    # Display an original image using cv2.imshow
    cv2.imshow('Original', frame)
   
    # discovers edges in the input image image and   
    # marks them in the output map edges   
    edges = cv2.Canny(frame, 100, 200, True)  
   
    # Display edges in a frame using cv2.imshow
    cv2.imshow('Edges', edges)
   
    # cv2.waitKey(1) & 0xFF == ord('q') is for local execution.
    # We use a short delay to allow the frame to render correctly.
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
   
# Close the window   
cap.release()  
   
# De-allocate any associated memory usage   
cv2.destroyAllWindows()