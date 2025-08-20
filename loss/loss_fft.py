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

class Loss_fft_function(Function):
    
    @staticmethod
    def forward(ctx, input, target):
        
        phi = 2*3.14*input
        alpha = target.mean().sqrt()
        obj = torch.cos(phi)+1j*torch.sin(phi)
        img = fft.fftn(alpha/128*obj)
        r = (abs(img)**2)-target
        outputs = F.mse_loss((abs(img)**2), target)
        
        ctx.save_for_backward(input, target, img, r, alpha, phi)
        
        return outputs

    @staticmethod
    def backward(ctx, grad):
        
        input, target, img, r, alpha, phi = ctx.saved_variables
        
        g1 = alpha*128*4*fft.ifftn(r*img)
        g1 = g1*(torch.sin(-phi)-1j*torch.cos(phi))
        g = torch.real(g1)
        
        grad_input = grad*g
        grad_target = grad*(-2*r)
        
        return grad_input, grad_target


class Loss_fft(nn.Module):
    def __init__(self, ):
        super(Loss_fft, self).__init__()
        
    def forward(self, phase, image):
        
        return Loss_fft_function.apply(phase, image)