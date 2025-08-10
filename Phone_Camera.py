import cv2
# Replace this URL with the one provided by the IP Webcam app, ensuring it ends with /video
url = 'http://192.168.29.45:8080/video'
cap = cv2.VideoCapture(url)
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    cv2.imshow('Mobile Camera', frame)
    if cv2.waitKey(1) & 0xFF == ord('S'):
        break
cap.release()
cv2.destroyAllWindows()
