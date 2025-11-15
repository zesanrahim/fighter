import cv2
import os

path = r"/Users/zesanrahim/dev/196/Left_Jab.mp4"
output_folder = r"/Users/zesanrahim/dev/196/output"
self_video_folder = r"/Users/zesanrahim/dev/196/self_videos"

# Loop through each video
for filename in os.listdir(self_video_folder):
    if filename.endswith(".mp4") or filename.endswith(".mov"):

        video_path = os.path.join(self_video_folder, filename)
        vid = cv2.VideoCapture(video_path)
        action = os.path.splitext(filename)[0]
        
        action_folder = os.path.join(output_folder, action)
        os.makedirs(action_folder, exist_ok=True)

        count, success = 0, True

        while success:
            success, image = vid.read()
            if not success:
                break


            if count % 2 == 0:
                file_path = os.path.join(action_folder, f"frame{count}.jpg")
                cv2.imwrite(file_path, image)

            count += 1

        vid.release()
