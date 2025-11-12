import cv2
import os

path = r"C:\Users\adamg\Desktop\COMP-3106\196\frame_splitting\videos\Right_uppercut.MOV"

vid = cv2.VideoCapture(path)

output_foler = r"C:\Users\adamg\Desktop\COMP-3106\196\data\1_entity\Right_uppercut"

count, success = 0, True
while success:
    success, image = vid.read() # Read frame
    if success: 

        file_path = os.path.join(output_foler, f"frame{count}.jpg")
        cv2.imwrite(file_path, image) # Save frame
        count += 1

vid.release()


### Videos, might need to split