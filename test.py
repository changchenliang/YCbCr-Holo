import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import time
import math
import cv2
import kornia
import psutil
import os
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from models.YCbCr_Holo_V1 import *
from models.YCbCr_Holo_V2 import *

# transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5/math.pi])])
transform = transforms.Compose([transforms.ToTensor()])

name = '236'
h = 768
w = 1536
image_path = 'example/' + name + '.jpg'
depth_path = 'example/' + name + '_depth.jpg'
image = Image.open(image_path).convert('RGB').resize((w, h))
image = transform(image).unsqueeze(0)#.cuda()
depth = Image.open(depth_path).convert('L').resize((w, h))
depth = transform(depth).unsqueeze(0)#.cuda()

PATH = 'trained_model/ycbcrholov1.pth'
model = YCbCrHoloV1()
# model = YCbCrHoloV2()
print('-->load Point_holo_CNN')
model.load_state_dict(torch.load(PATH, map_location=torch.device('cpu'), weights_only=True))
model.eval()
# model.cuda()
image = kornia.color.rgb_to_ycbcr(image)

start = time.time()
holo_amp, holo_phase = model(image, depth)
end = time.time()
print('running time is: %f %s' %(end-start, 'seconds'))

amp_rgb = kornia.color.ycbcr_to_rgb(holo_amp)
phase_rgb = kornia.color.ycbcr_to_rgb(holo_phase)
amp_rgb = amp_rgb.squeeze(0).squeeze(0).permute(1, 2, 0)
phase_rgb = phase_rgb.squeeze(0).squeeze(0).permute(1, 2, 0)
holo_amp = holo_amp.squeeze(0).squeeze(0).permute(1, 2, 0)
holo_phase = holo_phase.squeeze(0).squeeze(0).permute(1, 2, 0)
# output_amp = output_amp.squeeze(0).squeeze(0).permute(1, 2, 0)

holo_amp = np.array(holo_amp.detach().cpu())
holo_amp = holo_amp[:, :, [2, 1, 0]]
holo_phase = np.array(holo_phase.detach().cpu())
holo_phase = holo_phase[:, :, [2, 1, 0]]
amp_rgb = np.array(amp_rgb.detach().cpu())
amp_rgb = amp_rgb[:, :, [2, 1, 0]]
phase_rgb = np.array(phase_rgb.detach().cpu())
phase_rgb = phase_rgb[:, :, [2, 1, 0]]
# output_amp = np.array(output_amp.detach().cpu())
# output_amp = output_amp[:, :, [2, 1, 0]]
# image = image.squeeze(0).squeeze(0)

cv2.imwrite('example/' + name + '_amp_ycbcr_1.png', np.uint8(255*holo_amp))
cv2.imwrite('example/' + name + '_phase_ycbcr_1.png', np.uint8(255*holo_phase))
cv2.imwrite('example/' + name + '_amp_rgb_1.png', np.uint8(255*amp_rgb))
cv2.imwrite('example/' + name + '_phase_rgb_1.png', np.uint8(255*phase_rgb))
# cv2.imwrite('test/CGH/' + name + '/'+ name + '_output_amp.jpg', np.uint8(255*output_amp))
# cv2.imwrite('test/CGH/' + name + '/'+ name + '_image.jpg', np.uint8(255*image))
# print(torch.__version__)
##################################################################
##################################################################
#lamdaR=6.33e-7; lamdaG=5.32e-7; lamdaB=4.70e-7;
#dx=8e-6; dy=8e-6;
#gray=256;
#N=256;
#level=0:gray/N:gray;
#zmin=0.005;
#zmax=0.01;
#z=fliplr(zmin:(zmax-zmin)/(gray-1):zmax);









