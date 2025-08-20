# -*- coding: utf-8 -*-
"""
Created on Wed Apr 14 14:55:38 2021

@author: Administrator
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Mar 23 21:02:03 2021

@author: chang
"""

import torch
import torch.nn as nn
from torch.autograd import Function
import torch.nn.functional as F
import torch.fft as fft
import numpy as np
import math

class Loss_ang_3D_function(Function):
    
    @staticmethod
    def forward(ctx, input, target, depth, pixel_num=[128, 128], delta=8e-6, lamda=5.32e-7, layer_num=4):
        with torch.no_grad():
            level = torch.linspace(0, 1, layer_num+1)
            z = torch.linspace(0.16, 0.1, layer_num)
            dx = delta
            dy = delta
            mm = pixel_num[0]
            nn = pixel_num[1]
            fx=torch.linspace(-1/dx/2, 1/dx/2, mm)
            fy=torch.linspace(-1/dy/2, 1/dy/2, nn)
            FY, FX = torch.meshgrid(fx, fy)
        
#        transfer = []
#        img = []
#        mask = []
        rimg = []
        inv = 0
        img_loss = 0
        alpha = target.mean().sqrt()
        obj = torch.cos(input)+1j*torch.sin(input)
        for layer in range(layer_num):
            mask = ((depth >= level[layer]) & (depth < level[layer+1]))+0
            e_pha = 2*math.pi*z[layer]/lamda*torch.sqrt(1-(lamda**2)*(FX**2+FY**2))
            transfer = (torch.cos(e_pha)+1j*torch.sin(e_pha)).cuda()
            tmp = fft.fftshift(fft.fftn(fft.fftshift(alpha*obj)))
            imgt = fft.fftshift(fft.ifftn(fft.fftshift(tmp*transfer)))   
            img_loss += F.mse_loss((abs(imgt)**2)*mask, target*mask)
            
            rimg = ((abs(imgt)**2)-target)*imgt*mask
#            transfer.append(transfert)
            tmp1 = fft.fftshift(fft.fftn(fft.fftshift(rimg)))
            inv += fft.fftshift(fft.ifftn(fft.fftshift(tmp1/transfer)))
        
        outputs = img_loss
        
        ctx.save_for_backward(input, target, inv, alpha)
        
        return outputs

    @staticmethod
    def backward(ctx, grad):
        
        input, target, inv, alpha = ctx.saved_variables
        
#        r = (abs(img)**2)-target
#        inv = 0
#        for layer in range(layer_num):
#            tmp1 = fft.fftshift(fft.fftn(fft.fftshift(rimg[layer])))
#            inv += fft.fftshift(fft.ifftn(fft.fftshift(tmp1/transfer[layer])))
        g1 = alpha*4*inv
        g1 = g1*(-torch.sin(input)-1j*torch.cos(input))
        g = torch.real(g1)
        
        grad_input = grad*g
#        grad_target = grad*(-2*r)
        
        return grad_input, None, None, None, None, None, None, None


class Loss_ang_3D(nn.Module):
    def __init__(self, pixel_num, delta, lamda, layer_num):
        super(Loss_ang_3D, self).__init__()
        self.pixel_num = pixel_num
        self.delta = delta
        self.lamda = lamda
        self.layer_num = layer_num
        
    def forward(self, phase, image, depth):
        
        return Loss_ang_3D_function.apply(phase, image, depth, self.pixel_num, 
                                       self.delta, self.lamda, self.layer_num)
    
    
    