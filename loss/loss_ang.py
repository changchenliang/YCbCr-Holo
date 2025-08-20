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

class Loss_ang_function(Function):
    
    @staticmethod
    def forward(ctx, input, target, pixel_num=128, delta=8e-6, lamda=5.32e-7, z=0.1):
        with torch.no_grad():
            dx = delta
            dy = delta
            mm = pixel_num
            nn = pixel_num
            fx=torch.linspace(-1/dx/2, 1/dx/2, nn)
            fy=torch.linspace(-1/dy/2, 1/dy/2, mm)
            FY, FX = torch.meshgrid(fx, fy)
            e_pha = 2*math.pi*z/lamda*torch.sqrt(1-(lamda**2)*(FX**2+FY**2))
            transfer = (torch.cos(e_pha)+1j*torch.sin(e_pha))#.cuda()
        
        alpha = target.mean().sqrt()
        obj = torch.cos(input)+1j*torch.sin(input)
        tmp = fft.fftshift(fft.fftn(fft.fftshift(alpha*obj)))
        img = fft.fftshift(fft.ifftn(fft.fftshift(tmp*transfer)))      
        
        outputs = F.mse_loss((abs(img)**2), target)
        
        ctx.save_for_backward(input, target, img, transfer, alpha)
        
        return outputs

    @staticmethod
    def backward(ctx, grad):
        
        input, target, img, transfer, alpha = ctx.saved_variables
        
        r = (abs(img)**2)-target
        tmp1 = fft.fftshift(fft.fftn(fft.fftshift(r*img)))
        inv = fft.fftshift(fft.ifftn(fft.fftshift(tmp1/transfer)))
        g1 = alpha*4*inv
        g1 = g1*(-torch.sin(input)-1j*torch.cos(input))
        g = torch.real(g1)
        
        grad_input = grad*g
        grad_target = grad*(-2*r)
        
        return grad_input, grad_target, None, None, None, None


class Loss_ang(nn.Module):
    def __init__(self, pixel_num, delta, lamda, z):
        super(Loss_ang, self).__init__()
        self.pixel_num = pixel_num
        self.delta = delta
        self.lamda = lamda
        self.z = z
        
    def forward(self, phase, image):
        
        return Loss_ang_function.apply(phase, image, self.pixel_num, self.delta, self.lamda, self.z)
    
    
    