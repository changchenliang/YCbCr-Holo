import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LossData(nn.Module):
    def __init__(self, ):
        super(LossData, self).__init__()

    def forward(self, output1, output2, label1, label2):
        
        phi_pred = output2
        phi_gt = label2
        
        delta = torch.atan2(torch.sin(phi_pred-phi_gt), torch.cos(phi_pred-phi_gt))
        
        delta_avg = torch.mean(torch.mean(delta,dim=1,keepdim=True), dim=2, keepdim=True)
        
        CPD = delta - delta_avg
        
        real = output1 - label1 * torch.cos(CPD)
        imag = -label1 * torch.sin(CPD)
        
        loss = torch.mean(torch.sqrt(real**2 + imag**2))
        

        return loss







    
    
    