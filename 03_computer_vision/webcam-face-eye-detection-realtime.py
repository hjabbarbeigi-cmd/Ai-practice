import cv2

cam = cv2.VideoCapture(0)

face_model = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_model = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

if face_model.empty() or eye_model.empty():
    print("XML بارگذاری نشد!")
    exit()

while True:
    _ , img = cam.read()
    if img is None:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_model.detectMultiScale(gray)

    img2 = img.copy()

    if len(faces) > 0:
        x, y, w, h = faces[0]
        x1, y1 = x + w, y + h
        cv2.rectangle(img2, (x, y), (x1, y1), (0, 255, 0), 3)

        gray_face = gray[y:y1, x:x1]
        eyes = eye_model.detectMultiScale(
            gray_face, minSize=(30, 30), scaleFactor=1.1, minNeighbors=5
        )

        count = 0
        for (xe, ye, we, he) in eyes:
            count += 1
            cv2.rectangle(img2, (xe + x, ye + y),
                          (xe + x + we, ye + y + he), (0, 0, 255), 3)
            if count == 2:
                break

    cv2.imshow("hanie", img2)

    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()