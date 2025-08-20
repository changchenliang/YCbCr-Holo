# -*- coding: utf-8 -*-
"""
Created on Thu Feb 11 23:00:06 2021

@author: chang
"""

import os
import torch
import torch.utils.data as data
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def color_loader(path):
    return Image.open(path).convert('RGB')

def gray_loader(path):
    return Image.open(path).convert('L')


######################## train data #############################
class myImageFloder_train(data.Dataset):
    def __init__(self, image, depth, amp, phase, transform = None):
 
        self.image = image
        self.depth = depth
        self.amp = amp
        self.phase = phase
        self.transform = transform

    def __getitem__(self, index):
        image = self.image[index]
        depth = self.depth[index]
        amp = self.amp[index]
        phase = self.phase[index]

        input1 = color_loader(image)
        input2 = gray_loader(depth)
        output1 = color_loader(amp)
        output2 = color_loader(phase)     
        # th, tw = 512, 1024
        # input1 = input1.resize((tw, th), Image.ANTIALIAS)
        # input2 = input2.resize((tw, th), Image.ANTIALIAS)
        # output1 = output1.resize((tw, th), Image.ANTIALIAS)
        # output2 = output2.resize((tw, th), Image.ANTIALIAS)   
        # output1 = np.ascontiguousarray(output1, dtype=np.float32)
        # output2 = np.ascontiguousarray(output2, dtype=np.float32)

        input1 = self.transform(input1)
        input2 = self.transform(input2)
        output1 = self.transform(output1)
        output2 = self.transform(output2)

        return input1, input2, output1, output2

    def __len__(self):
        return len(self.image)


######################## validation data #############################
# class myImageFloder_val(data.Dataset):
#     def __init__(self, image, depth, amp, phase, transform = None):
 
#         self.image = image
#         self.depth = depth
#         self.amp = amp
#         self.phase = phase
#         self.transform = transform

#     def __getitem__(self, index):
#         image = self.image[index]
#         depth = self.depth[index]
#         amp = self.amp[index]
#         phase = self.phase[index]

#         input1 = gray_loader(image)
#         input2 = gray_loader(depth)
#         output1 = gray_loader(amp)
#         output2 = gray_loader(phase)  
#         output1 = np.ascontiguousarray(output1, dtype=np.float32)
#         output2 = np.ascontiguousarray(output2, dtype=np.float32)

#         input1 = self.transform(input1)
#         input2 = self.transform(input2)
#         output1 = output1/255
#         output2 = output2/255

#         return input1, input2, output1, output2

#     def __len__(self):
#         return len(self.image)
    