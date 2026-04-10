import cv2
img = cv2.imread('C:\\Users\\gupta\\OpenCV\\two-birds-perched-twig-orange-cheeked-waxbill-34508046.webp')
edges = cv2.Canny(img,200,300,True)
cv2.imshow("Edge Detected Image", edges)  
cv2.imshow("Original Image", img)  
cv2.waitKey(40000)  # waits until a key is pressed  
cv2.destroyAllWindows() 