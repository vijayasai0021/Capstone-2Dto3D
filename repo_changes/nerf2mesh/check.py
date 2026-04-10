import json, numpy as np 
from PIL import Image 
scene = 'D:/Projects/nerf_project/nerf_synthetic/chair' 
with open(scene + '/transforms_train.json') as f: 
    meta = json.load(f) 
img_path = scene + '/' + meta['frames'][0]['file_path'] + '.png' 
img = np.array(Image.open(img_path)) 
print('Shape:', img.shape, 'dtype:', img.dtype) 
