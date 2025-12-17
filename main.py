import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
import cv2
import imgbasics
import scipy.ndimage
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn import metrics
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
import json
import warnings
warnings.filterwarnings('ignore')
import kagglehub
import imgclass

classifier = imgclass.ImageClassifier(img_size=(224,224))
classifier.load_model('my_image_classifier.keras')
label, confidence = classifier.predict_image('testai2.png')
print(f"Predicted: {label} (confidence: {confidence:.2%})")
