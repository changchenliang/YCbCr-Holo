import torch.utils.data as data

from PIL import Image
import os
import os.path

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


###################### training data ############################
def dataloader_train(filepath):

    image_left=[]
    image_right=[]
    amp=[]
    phase=[]
    samples=5000

    imm_l = os.listdir(filepath + 'image/')
    for im in imm_l:
        if is_image_file(filepath + 'image/' + im):
            image_left.append(filepath + 'image/' + im)
        
        if is_image_file(filepath + 'depth/' + im):
            image_right.append(filepath + 'depth/' + im)
            
        if is_image_file(filepath + 'holo_abs/' + im):
            amp.append(filepath + 'holo_abs/' + im)
            
        if is_image_file(filepath + 'holo_phase/' + im):
            phase.append(filepath + 'holo_phase/' + im)
    
    return image_left[0:samples], image_right[0:samples], amp[0:samples], phase[0:samples]



###################### validation data ############################
def dataloader_val(filepath):

    image_left=[]
    image_right=[]
    amp=[]
    phase=[]
    samples=10
   
    imm_l = os.listdir(filepath + 'image_left/')
    for im in imm_l:
        if is_image_file(filepath + 'image_left/' + im):
            image_left.append(filepath + 'image_left/' + im)
        
        if is_image_file(filepath + 'image_right/' + im):
            image_right.append(filepath + 'image_right/' + im)
            
        if is_image_file(filepath + 'holo_abs/' + im):
            amp.append(filepath + 'holo_abs/' + im)
            
        if is_image_file(filepath + 'holo_phase/' + im):
            phase.append(filepath + 'holo_phase/' + im)
    
    return image_left[0:samples], image_right[0:samples], amp[0:samples], phase[0:samples]


