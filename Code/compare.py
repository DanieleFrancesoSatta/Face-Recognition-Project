import os
import cv2
from mtcnn import MTCNN
import numpy as np
import face_recognition as fr
import json
from crop_and_rotate import main_c_r
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.metrics import det_curve, DetCurveDisplay
# Patch: forza verbose=0 in model.predict() per disattivare la progress bar
import tensorflow as tf

original_predict = tf.keras.Model.predict

def silent_predict(self, *args, **kwargs):
    kwargs['verbose'] = 0
    return original_predict(self, *args, **kwargs)
tf.keras.Model.predict = silent_predict

TRESHHOLD=0.5


try:
    with open("Memory/embeddings.json", "r") as f:
        gallery = json.load(f)
    with open("Memory/probe_embedding.json", "r") as f:
        probe = json.load(f)
    print(f"file json loaded..:{len(gallery)} gallery embeddings e {len(probe)} probe embeddings ")    
except Exception as e:
    print(f"Error: {e}")

distance_matrix = []
cont=0
with open("Memory/distance.json","r")as f:
    try:
        loaded_distances = json.load(f)
    except json.decoder.JSONDecodeError as e:
        for i,img_probe in tqdm(enumerate(probe),desc="Processing the distances.."):
            for j,img_gallery in enumerate(gallery):
                tmp_diz={
                    'imgA': f"{img_probe['image_path']}",
                    'imgB': f"{img_gallery['image_path']}",
                    'distance': fr.face_distance(np.array(img_probe['embedding']),
                                                 np.array(img_gallery['embedding'])).tolist()
                }
                distance_matrix.append(tmp_diz)
                cont+=1
        
        f.close()
        with open("Memory/distance.json","w")as f:
            json.dump(distance_matrix, f, indent=4)

print(f"{cont} comparisons done successfully")
#---------------------------------------------------------------------------------------------

#ROC curve
#quanto bene il tuo sistema distingue le due classi a tutti i livelli di tolleranza
y_true=[] #1 if the face is actually from the same pearson,0 if not
distances=[] #distance from two faces (lower is better)
y_pred=[] #1 if the system predicts are the same, 0 if not
scores=[] # 1- dist (higher is better)
with open("Memory/distance.json","r")as f:
    file=json.load(f)

for comparison in file:
    filenameA= os.path.basename(comparison['imgA'])     
    first_partA =filenameA.split('.')[0]
    filenameB= os.path.basename(comparison['imgB'])     
    first_partB =filenameB.split('_')[0]
    dist=float(comparison['distance'][0])

    if first_partA==first_partB:
        y_true.append(1)
        
    else:
        y_true.append(0)    
        

    y_pred.append(1 if dist <= TRESHHOLD else 0)
    #print(f"A:{first_partA}\B:{first_partB}   dist:{dist}-,ytrue:{1 if first_partA==first_partB else 0}-y_pred: {1 if dist <= TRESHHOLD else 0}- score:{1-dist}")
    scores.append(1-dist)



    #se y_true è 0 e c'è match allora è un fals positive
    #se y_true è 1 e c'è match allora è true positive
    #se y_true è 1 e non c'è match allore è un false negative
    #se y_true è 0 e non c'è match allora è un true negative

fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
roc_auc = auc(fpr, tpr)


genuine_scores = [s for s, label in zip(scores, y_true) if label == 1]
impostor_scores = [s for s, label in zip(scores, y_true) if label == 0]

fig, axes = plt.subplots(2,3)

axes[0,0].plot(fpr, tpr, lw=2, label=f'ROC curve')
axes[0,0].plot([0,1], [0,1], linestyle='--',color='grey')
axes[0,0].set_xlabel('False Positive Rate')
axes[0,0].set_ylabel('True Positive Rate')
axes[0,0].set_title('ROC Curve')
axes[0,0].legend(loc='lower right')
axes[0,0].grid(True)

#---------------------------------------------------------------------------------------------
# Confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=[1,0])
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['Genuine', 'Impostor']).plot(cmap='Reds',ax=axes[0,1], colorbar=False)
axes[0, 1].set_title("Confusion Matrix")

#---------------------------------------------------------------------------------------------
# Score Distribution
axes[1,0].hist(genuine_scores,bins=100,density=True,alpha=0.5,label="Genuine")
axes[1,0].hist(impostor_scores,bins=100, density=True,alpha=0.5, label="Impostor")
axes[1,0].axvline(x=1 - TRESHHOLD,color='black',linestyle='--',label=f"Treshhold")
axes[1,0].set_title("Score Distribution")
axes[1,0].set_xlabel("Score (1 - distance)")
axes[1,0].set_ylabel("Density")
axes[1,0].legend()
axes[1,0].grid(True)

#---------------------------------------------------------------------------------------------
#CMS curve
ranks=[]
cms_distances=[]
probe_processed=[]
for comparison in loaded_distances:
    cms_distances=[]
    imgA=comparison['imgA']
    if imgA in probe_processed:
        continue
    for comparison in loaded_distances:
        if comparison['imgA']==imgA:
            cms_distances.append(comparison)
            
    probe_processed.append(imgA)        

    cms_distances.sort(key=lambda x:x['distance'][0])
    #for distance in cms_distances:
    #    print(distance['distance'])
    for i,distance in enumerate(cms_distances,start=1):
        
        filenameA= os.path.basename(distance['imgA'])     
        first_partA =filenameA.split('.')[0]
        filenameB= os.path.basename(distance['imgB'])     
        first_partB =filenameB.split('_')[0]

        if first_partA==first_partB:
            ranks.append(i)
            break

k_max=10
N=len(ranks)
cms= np.zeros(k_max,dtype=float)

for r in ranks:
    if r<=k_max:
        cms[r-1:]+=1

cms=cms/N

axes[1,1].plot(np.arange(1, k_max+1), cms, marker='o', linestyle='-', label='CMS Curve')
axes[1,1].set_xlabel("Rank (k)")
axes[1,1].set_ylabel("Recognition Rate (TPIR)")
axes[1,1].set_title("Cumulative Match Score (CMS) Curve")
axes[1,1].set_xticks(np.arange(1, k_max+1, step=2))
axes[1,1].set_ylim(0, 1.0)
axes[1,1].grid(True)
#-----------------------------------------------------------------------------------------------------------
#DET curve
fmr,fnmr,thresholds_det = det_curve(y_true, scores, pos_label=1)
det_display = DetCurveDisplay(fpr=fmr, fnr=fnmr, estimator_name='Face Recognition System')
det_display.plot(ax=axes[1, 2])
axes[1,2].set_title("DET Curve")
axes[1,2].grid(True)
axes[1,2].legend(loc='upper right')

#---------------------------------------------------------------------------------------------

#FNMR vs FMR
with open("Memory/distance.json",'r') as f:
    loaded_distances=json.load(f)
distances =[]
for dis in loaded_distances:
    distances.append(dis['distance'][0])
thresholds = np.linspace(np.min(distances), np.max(distances), num=50)
fmr=[] # FALSE MATCH RATE
fnmr=[] # FALSE NEGATIVE MATCH RATE

#é un FP se t_pred=1 e y_true=0
# è un FN se t_pred=0 e y_true=1
# e un TP se y_true e y_pred =1
#è un TN se y_true e y_pred =0
for thr in tqdm(thresholds, desc="Processing thresholds"):
    scores=[]
    y_true=[]
    y_pred=[]
    for comparison in loaded_distances:
        filenameA= os.path.basename(comparison['imgA'])     
        first_partA =filenameA.split('.')[0]
        filenameB= os.path.basename(comparison['imgB'])     
        first_partB =filenameB.split('_')[0]
        dist=float(comparison['distance'][0])

        if first_partA==first_partB:
            y_true.append(1)

        else:
            y_true.append(0)    


        y_pred.append(1 if dist<= thr else 0)
        
        scores.append(1-dist)
    cont_fp=0 #False positive
    cont_fn=0 #Fasle negative
    cont_tp=0 #Tue positive
    cont_tn=0 #True Negative
    for i in range(len(y_true)):
        if y_true[i]==0 and y_pred[i]==1:
            cont_fp+=1
        elif y_true[i]==0 and y_pred[i]==0:
            cont_tn+=1
        elif y_true[i]==1 and y_pred[i]==1:
            cont_tp+=1
        elif y_true[i]==1 and y_pred[i]==0:
            cont_fn+=1       

    if (cont_fp+cont_tn)==0:
         fmr.append(0)
    else:
        fmr.append(cont_fp/(cont_fp+cont_tn))
        
    if(cont_tp+cont_fn)==0:
        fnmr.append(0)  
    else:      
        fnmr.append(cont_fn/(cont_tp+cont_fn))

axes[0,2].plot(thresholds,fmr,  linestyle='-', label='FMR')
axes[0,2].plot(thresholds,fnmr, linestyle='-', label='FNMR')
axes[0,2].set_xlabel("Threshold")
axes[0,2].set_ylabel("Rate")
axes[0,2].set_title("FNMR vs FMR")
axes[0,2].grid(True)
axes[0,2].legend()

#---------------------------------------------------------------------------------------------
plt.tight_layout()
plt.show()

