import json
import face_recognition as fr
import os
import tqdm
from crop_and_rotate import main_c_r
from mtcnn import MTCNN
import cv2
face_detector=MTCNN()
# Patch: forza verbose=0 in model.predict() per disattivare la progress bar
import tensorflow as tf
original_predict = tf.keras.Model.predict

def silent_predict(self, *args, **kwargs):
    kwargs['verbose'] =0
    return original_predict(self, *args, **kwargs)
tf.keras.Model.predict = silent_predict


def process_images(gallery_path):
    embeddings =[]
    images = os.listdir(gallery_path)
    error_images=[]
    for img in tqdm.tqdm(images, desc="creating the embeddings.."):
        img_path = os.path.join(gallery_path, img)  
        image = fr.load_image_file(img_path)
        try:
            embedding_tmp = fr.face_encodings(image)
            if len(embedding_tmp)==0:
                print(f"Error during the processing of the image's embedding: {img}")
            embedding_list = [e.tolist() for e in embedding_tmp]

            new_element = {
                "image_path": img_path,
                "embedding": embedding_list
            }

            if len(embedding_list) > 0:
                embeddings.append(new_element)
        except Exception as e:
            print(f"No face detected before process the embedding: {e}")
    return embeddings

if __name__=="__main__":
    probe_embeddings_file_path ="Memory/probe_embedding.json"
    dataset_embeddings_path="Memory/embeddings.json"

    
    if os.path.exists(dataset_embeddings_path) and os.path.getsize(dataset_embeddings_path) > 0:
        with open(dataset_embeddings_path, 'r') as f:
            file = json.load(f)
    else:
        file =None

    if not file:
        embeddings_gallery= process_images("imgs_cropped_and_aligned")
        print("Writing all the embeddings into the file...")
        with open(dataset_embeddings_path, 'w') as f:
            json.dump(embeddings_gallery, f, indent=4)
    else:
        print("Embeddings dataset already processed..")

    Probe_path= "Probe"
    probe_cropped_path= "Probe_c_r"
    imgs_probe_cropped =[]

    
    if os.path.exists(probe_embeddings_file_path) and os.path.getsize(probe_embeddings_file_path) > 0:
        with open(probe_embeddings_file_path,'r') as f:
            file = json.load(f)
    else:
        file =None

    if not file:
        for img in tqdm.tqdm(os.listdir(Probe_path), desc="Cropping and aligning Prob's images..."):
            img_path= os.path.join(Probe_path, img)
            img_loaded= cv2.imread(img_path)
            img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            result=face_detector.detect_faces(img_loaded)
            if len(result) > 0:
                img_cropped =main_c_r(img_loaded, result[0])
                if img_cropped is not None:
                    cropped_img_path=os.path.join(probe_cropped_path, img)
                    img_cropped=cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
                    cv2.imwrite(cropped_img_path, img_cropped)

        embeddings_probe = process_images(probe_cropped_path)
        print("Writing all the Probe's embedding into the file...")
        with open(probe_embeddings_file_path, 'w') as f:
            json.dump(embeddings_probe, f, indent=4)
    else:
        print("Probe's embedding already processed..")





