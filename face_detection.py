import cv2

# get first webcam on device
webcam = cv2.VideoCapture(0)

while True:
    _, img = webcam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imshow("webcam", img)
    key = cv2.waitKey(10)
    if key == 27:
        break
    
webcam.release()    
cv2.destroyAllWindows()