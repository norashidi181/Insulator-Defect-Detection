import numpy as np
import cv2 as cv
from keras import models
from skimage import transform, exposure
from ultralytics import YOLO
from time import time
from PIL import Image
from customtkinter import CTkImage


# IMAGE PREPROCESSING FUNCTION
def image_processing(image):
    image = transform.resize(image, (32, 32))  # Resizing images to 32x32 pixels.
    image = exposure.equalize_adapthist(image,
                                        clip_limit=0.1)  # Applying Histogram Equalization to standardize lighting.
    image = image.astype("float32") / 255.0  # Normalizing image values between 0 and 1.
    return image


def getClassName(classNo):
    classes = [

    ]
    return classes[classNo]


def predictImage(image, model):
    image = image_processing(image)
    image = image.reshape(1, 32, 32, 3)
    prediction = model.predict(image, verbose=0)
    return prediction


def start_webcam_inference(model_name, condition_prerecorded, camgui=None):
    frameWidth = 640  # CAMERA RESOLUTION
    frameHeight = 640
    brightness = 180
    threshold = 0.5  # PROBABILITY THRESHOLD
    font = cv.FONT_HERSHEY_SIMPLEX

    # SET UP THE VIDEO CAMERA
    if condition_prerecorded:
        print("\nLoading Video...")
        cap = cv.VideoCapture(r"video.mp4")
    else:
        print("\nSetting up webcam...")
        cap = cv.VideoCapture(0)
    cap.set(3, frameWidth)
    cap.set(4, frameHeight)
    cap.set(10, brightness)

    # IMPORT THE TRAINED MODEL
    print("\nLoading models from disk...")
    t1 = time()
    yolo_model = YOLO("./runs/detect/train/weights/best.pt")
    print(f"Loaded YOLO model. Took {time() - t1} seconds.")
    t1 = time()
    model = models.load_model('./Models/' + model_name)
    print(f"Loaded CNN model. Took {time() - t1} seconds.")

    print("\nBeginning inference...")
    while True:
        # READING IMAGE
        success, imgOriginal = cap.read()
        if condition_prerecorded:
            imgOriginal = cv.resize(imgOriginal, (640, 480))
        img = np.asarray(imgOriginal)

        # DETECTING 
        results = yolo_model.predict(source=img, verbose=True)
        img_plotted = results[0].plot()
        x1, y1, x2, y2 = 0, 0, 0, 0
        detected = False
        # noinspection PyBroadException
        try:
            boxes = results[0].boxes
            box = boxes[0]  # returns one box
            x1 = int(box.xyxy[0][0])
            y1 = int(box.xyxy[0][1])
            x2 = int(box.xyxy[0][2])
            y2 = int(box.xyxy[0][3])
            detected = True
        except Exception:
            pass

        if detected:
            roi = img[y1:y2, x1:x2]

        
            predictions = predictImage(roi, model)
            classIndex = np.argmax(predictions)
            probabilityValue = np.amax(predictions)

            # SHOWING RESULTS
            if probabilityValue > threshold:
                cv.putText(img_plotted, "CLASS: " + str(classIndex) + " " + str(getClassName(classIndex)), (8, 24),
                           font, 0.50, (0, 0, 255), 1, cv.LINE_AA)
                cv.putText(img_plotted, "PROBABILITY: " + str(round(probabilityValue * 100, 2)) + "%", (8, 48),
                           font, 0.50, (0, 0, 255), 1, cv.LINE_AA)
                print(f"Detected .\tClass: {classIndex}\t"
                      f"Probability: {round(probabilityValue * 100, 2):02.2f}%\t\t"
                      f"Name: {getClassName(classIndex)}")

        if camgui is None:
            cv.imshow("e", img_plotted)
        else:
            cvimage = cv.cvtColor(img_plotted, cv.COLOR_BGR2RGBA)
            image = Image.fromarray(cvimage)
            imgctk = CTkImage(image, size=(640, 480))
            camgui.image_label.configure(image=imgctk)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    print("Closing Inference Window...")
