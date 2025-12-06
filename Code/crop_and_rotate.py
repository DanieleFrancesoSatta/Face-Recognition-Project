import os
import cv2
from mtcnn import MTCNN
import numpy as np

def crop_image(img,x,y,x2,y2):
    return img.copy()[y:(y2+20), x:(x2+20)]

face_detector=MTCNN()

def align_face(img,keypoints):
    #print("Sono in alignface")
    left_eye =keypoints['left_eye']
    right_eye =keypoints['right_eye']

    # angle between eyes
    dx =right_eye[0]-left_eye[0]
    dy =right_eye[1]-left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    # center between eyes
    eyes_center = ((left_eye[0] +right_eye[0])//2,(left_eye[1] + right_eye[1])//2)

    # Matrice di rotazione
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale=1)

    # rotate img
    aligned = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),flags=cv2.INTER_CUBIC)
    
    img_cropped=None
    results = face_detector.detect_faces(aligned)
    #print("cerco il volto dopo averlo ruotato")
    if results:
        #print("ho trovato il volto")
        x1, y1, w, h = results[0]['box']
        x2 = x1 + w
        y2 = y1 + h
        #cv2.rectangle(aligned, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #cv2.imshow("Immagine allineata", aligned)
        #cv2.waitKey(0)
        img_cropped = crop_image(aligned, x1, y1, x2, y2)
        
    
    else:
        print("No face detected..")       
    return img_cropped

def main_c_r(img, result):
    #print("Sono in main_c_r")
    img_cropped = None
    if result and len(result) > 0:  
       # print("Sonon nell'if di main cr")
        face = result  
        x1, y1, w, h = face['box']
        x2 = x1 + w
        y2 = y1 + h
        keypoints = face['keypoints']
        img_cropped = align_face(img, keypoints)
    else:
        print("No face detected..")
    return img_cropped


