import cv2
import os

path = r"/Users/zesanrahim/dev/196/Left_Jab.mp4" # Not used, but kept from original
output_folder = r"/Users/zesanrahim/dev/196/output_4"
self_video_folder = r"/Users/zesanrahim/dev/196/self_videos"

sampling_rates = {
    "Neutral": 1,         
    "Right_uppercut": 2,  
    "Left_Jab": 1,
    "Left_kick": 2,
    "Left_knee": 2,
    "Left_uppercut": 2,
    "Right_Cross": 1,
    "Right_kick": 2,
    "Right_Knee": 2
    
}

default_rate = 2 


for filename in os.listdir(self_video_folder):
    if filename.endswith(".mp4") or filename.endswith(".mov"):

        video_path = os.path.join(self_video_folder, filename)
        vid = cv2.VideoCapture(video_path)
        

        action = os.path.splitext(filename)[0]
        

        sampling_frequency = sampling_rates.get(action, default_rate)
        
    
        action_folder = os.path.join(output_folder, action)
        os.makedirs(action_folder, exist_ok=True)

        count, success = 0, True

        while success:
            success, image = vid.read()
            if not success:
                break


            if count % sampling_frequency == 0:

                file_path = os.path.join(action_folder, f"frame{count}.jpg")
                cv2.imwrite(file_path, image)

            count += 1

        vid.release()