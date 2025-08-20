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
    def forward(ctx, obj, obj_target, pixel_num=[128, 128], delta=6.4e-6, lamda=5.32e-7, z=0.1):
        with torch.no_grad():
            dx = delta
            dy = delta
            fx=torch.linspace(-1/dx/2, 1/dx/2, pixel_num[1])
            fy=torch.linspace(-1/dy/2, 1/dy/2, pixel_num[0])
            FY, FX = torch.meshgrid(fx, fy)
            e_pha = 2*math.pi*z/lamda*torch.sqrt(1-(lamda**2)*(FX**2+FY**2))
            transfer = (torch.cos(e_pha)+1j*torch.sin(e_pha)).cuda()
            
        # obj_target = camp * (torch.cos(cphase)+1j*torch.sin(cphase))    
        tmp_target = fft.fftshift(fft.fftn(fft.fftshift(obj_target)))
        img_target = fft.fftshift(fft.ifftn(fft.fftshift(tmp_target*transfer)))
        img_target = img_target/(abs(img_target).max())
        target = abs(img_target)**2
        
        alpha = torch.Tensor([1]).cuda()#target.mean().sqrt()
#        alpha = (target.sum()/abs(obj).sum()).sqrt()
#        obj = amp * (torch.cos(phi)+1j*torch.sin(phi))
        tmp = fft.fftshift(fft.fftn(fft.fftshift(alpha*obj)))
        img = fft.fftshift(fft.ifftn(fft.fftshift(tmp*transfer)))   
        # print((abs(img)**2).mean().sqrt())
        # print(target.mean().sqrt())
        
        outputs = F.mse_loss((abs(img)**2), target)
        
        ctx.save_for_backward(obj, target, img, transfer, alpha)
        
        return outputs

    @staticmethod
    def backward(ctx, grad):
        
        obj, target, img, transfer, alpha = ctx.saved_variables
        
        r = (abs(img)**2)-target
        tmp1 = fft.fftshift(fft.fftn(fft.fftshift(r*img)))
        inv = fft.fftshift(fft.ifftn(fft.fftshift(tmp1/transfer)))
        g1 = alpha*4*inv
#        g_amp = torch.real(g1*(torch.cos(phi)+1j*torch.sin(phi)))
#        g_phi = torch.real(g1*(-torch.sin(phi)-1j*torch.cos(phi))*amp)
        
#        grad_amp = grad*g_amp
#        grad_phi = grad*g_phi
        grad_obj = grad*(g1)
#        grad_target = grad*(-2*r)
        
        return grad_obj, None, None, None, None, None, None


class Loss_ang_complex(nn.Module):
    def __init__(self, pixel_num, delta, lamda, z):
        super(Loss_ang_complex, self).__init__()
        self.pixel_num = pixel_num
        self.delta = delta
        self.lamda = lamda
        self.z = z
        
    def forward(self, obj, obj_target):
        
        return Loss_ang_function.apply(obj, obj_target, self.pixel_num, self.delta, self.lamda, self.z)
    
    
    