import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import cv2
import random
import kornia
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from loss import perceptualloss as perceptualloss
from train_data_loader import listflowfile_ycbcr as lt
from train_data_loader import dataloader_ycbcr as DA
from models.YCbCr_Holo_V1 import *
from models.YCbCr_Holo_V2 import *

epoch=60
batch_size=2
lr_decay=0.5
milestone=[10, 20, 50, 100, 150, 200, 300, 400, 600, 800]
seed=1
model_type="ycbcrholov1"
height=512
width=1024
zmax=0.012

datapath = 'datasets/mono/train_nomid_occ/' + str(width) + str(height) +'_zmax' + str(zmax) + '_YCbCr' +'/'
#transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
transform = transforms.Compose([transforms.ToTensor()])

left, right, amp, phase = lt.dataloader_train(datapath)
trainloader = torch.utils.data.DataLoader(DA.myImageFloder_train(left, right, amp, phase, transform=transform), 
                                          batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)


## load model
if model_type == "ycbcrholov1": 
    model = YCbCrHoloV1()   
    
if model_type == "ycbcrholov2": 
    model = YCbCrHoloV2() 
    
model.cuda()

#optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.0001)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestone, gamma=lr_decay)

loss_save = []
loss2_save = []
# z1 = 0.004

for epoch in range(epoch):  # loop over the dataset multiple times
    running_loss = 0.0
    running_loss2 = 0.0
    index = 0
    
    for i, data in enumerate(trainloader, 0):
        # zero the parameter gradients
        model.train()
        optimizer.zero_grad()
        
        # get the inputs; data is a list of [inputs, labels]
        input1, input2, label1, label2 = data
        input1, input2, label1, label2 = input1.cuda(), input2.cuda(), label1.cuda(), label2.cuda()
        B, C, H, W=input1.shape

        # forward + backward + optimize
        holo_amp, holo_phase = model(input1, input2)
        holo_amp_rgb = kornia.color.ycbcr_to_rgb(holo_amp)
        holo_phase_rgb = kornia.color.ycbcr_to_rgb(holo_phase)
        label1_rgb = kornia.color.ycbcr_to_rgb(label1)
        label2_rgb = kornia.color.ycbcr_to_rgb(label2)
        
        loss1 = F.mse_loss(holo_amp, label1) + F.mse_loss(holo_phase, label2) + F.mse_loss(holo_amp_rgb, label1_rgb) + F.mse_loss(holo_phase_rgb, label2_rgb)
        # output1 = output1.squeeze(1)
        # output2 = output2.squeeze(1)
        
        # loss1 = F.mse_loss(output1, label1) + F.mse_loss(output2, label2) #+ (0.001/outputs.std())
        #loss = loss_data(output1, output2, label1, label2)
        # obj_slm = 1 * torch.exp(1j * (2 * math.pi * poh - math.pi))
        # img = angular_spectrum(obj_slm, dx=6.4e-6, dy=6.4e-6, lamda=5.20e-7, z=z1) 
        # imgabs = abs(img)
        
        loss = loss1 #+ lossRGB/layer_num
        
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
#        if i % 10 == 9:    # print every 2000 mini-batches
        print('[%d, %5d] loss: %.6f' %(epoch + 1, i + 1, loss.item()))
        # running_loss = 0.0
        
    scheduler.step()
    loss_save.append(running_loss/len(trainloader))
    
    
    # for i2, data2 in enumerate(validloader, 0):
    #     input1_val, label1_val, label2_val = data2
    #     input1_val, label1_val, label2_val = input1_val.cuda(), label1_val.cuda(), label2_val.cuda()
    #     with torch.no_grad():
    #         output1_val, output2_val = model(input1_val)
    #         output1_val = output1_val.squeeze(1)
    #         output2_val = output2_val.squeeze(1)        
    #         loss2 = F.mse_loss(output1_val, label1_val) + F.mse_loss(output2_val, label2_val) #+ (0.001/outputs.std())
    #         running_loss2 += loss2.item()
    # loss2_save.append(running_loss2/len(validloader))
    

print('Finished Training')
# loss_save = np.array(loss_save)
# np.savetxt('loss_to_epochs_train.txt', loss_save)
# loss2_save = np.array(loss2_save)
# np.savetxt('loss_to_epochs_val.txt', loss2_save)

PATH = 'trained_model/' + model_type +'.pth'
torch.save(model.state_dict(), PATH)

