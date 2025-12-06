import os
import cv2
import face_recognition as fr
import multiprocessing as mp
import numpy as np
from mtcnn import MTCNN
from tqdm import tqdm
import time
from crop_and_rotate import main_c_r
# Patch: forza verbose=0 in model.predict() per disattivare la progress bar
import tensorflow as tf
original_predict = tf.keras.Model.predict

def silent_predict(self, *args, **kwargs):
    kwargs['verbose'] = 0
    return original_predict(self, *args, **kwargs)

tf.keras.Model.predict = silent_predict



def process_images(core, start, end, gallery_filenames, gallery_path):
    face_detector = MTCNN()
    non_detected_imgs_core =[]
    imgs_cropped_and_roted=[]
    processed_img_names =[]  
    
    for i in tqdm(range(start, end), desc=f"Core [{core}]", position=core):
        img_name = gallery_filenames[i]
        img_path = os.path.join(gallery_path, img_name)

        try:
            img = cv2.imread(img_path) #BGR image
            img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB) #rgb image 
            altezza, larghezza = img.shape[:2]
            ratio = 400 / larghezza
            nuova_altezza = int(altezza * ratio)
            img = cv2.resize(img, (400, nuova_altezza))
            try:
                result = face_detector.detect_faces(img)
            except Exception as e:
                print(f"No face detected: {img_path}")
                non_detected_imgs_core.append(img_name)
                continue

            if result:
                x1, y1, w, h = result[0]['box']
                x2 = x1 + w
                y4 = y1 + h
                img_cropped_and_roted = main_c_r(img, result[0])
                img_cropped_and_roted = cv2.resize(img_cropped_and_roted, (160, 160))
                if img_cropped_and_roted is not None:
                    imgs_cropped_and_roted.append(img_cropped_and_roted)
                    processed_img_names.append(img_name)  
                else:
                    non_detected_imgs_core.append(img_name)
            else:
                non_detected_imgs_core.append(img_name)

        except Exception as e:
            print(f"[Core {core}] Error with img {img_name}: {e}")
            non_detected_imgs_core.append(img_name)

    print(f"[Core {core}] Done. Non detected imgs: {len(non_detected_imgs_core)}")

    
    discard_path = "discard_imgs"
    os.makedirs(discard_path, exist_ok=True)
    
    for img_name in non_detected_imgs_core:
        original_path = os.path.join(gallery_path, img_name)
        img = cv2.imread(original_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_path = os.path.join(discard_path, img_name)
        
        if img is not None:
            img = cv2.convertScaleAbs(img)
            img =cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
            cv2.imwrite(img_path, img)
        else:
            print(f"[Core {core}] error loading {img_name}")

   
    save_path = "imgs_cropped_and_aligned"
    os.makedirs(save_path, exist_ok=True)
    
    
    for img, img_name in zip(imgs_cropped_and_roted, processed_img_names):
        img_path = os.path.join(save_path, img_name)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.convertScaleAbs(img)
            
            cv2.imwrite(img_path, img)
        else:
            print(f"[Core {core}] Error saving {img_name}")


def main():
    gallery_path = "Gallery"
    gallery_filenames = os.listdir(gallery_path)
    print(f"Lenght of gallery: {len(gallery_filenames)}")
    N_CORE = 6
    chunk = len(gallery_filenames)// N_CORE
    processes = []

    for c in range(N_CORE):
        start = c *chunk
        end = (c + 1) * chunk if c!= (N_CORE- 1) else len(gallery_filenames)
        p = mp.Process(target=process_images, args=(c, start, end, gallery_filenames, gallery_path))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    tot_result={}
    tot_discarded=0
    discard_path="discard_imgs"
    


    tot_result.update({'Discarded': {len(os.listdir(discard_path))}})


    save_path="imgs_cropped_and_aligned"

    
    tot_result.update({'Saved': {len(os.listdir(save_path))}})


    return tot_result
    

if __name__ == "__main__":
    inizio = time.time()
    tot_=main()
    fine = time.time()

    elapsed_time = fine - inizio
    hours, rem = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(rem, 60)

    print(f"\nTime taken: {int(hours)} ore, {int(minutes)} minutes,\
           {seconds:.2f} seconds\nTot discarded: {tot_['Discarded']}\nTot saved: {tot_['Saved']}")