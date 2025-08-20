import torch
import torch.nn as nn
from torch.autograd import Variable
import math
from collections import OrderedDict
import numpy as np
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo

affine_par = True

# __all__ = ['MSResNet', 'msresnet']


def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1)


## ResBlock
class ResBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes):
        super(ResBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, affine = affine_par)
        for i in self.bn1.parameters():
            i.requires_grad = False
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        # self.relu = nn.Tanh()
        self.conv1 = conv3x3(inplanes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes, affine = affine_par)
        for i in self.bn2.parameters():
            i.requires_grad = False
        self.conv2 = conv3x3(planes, planes, stride=1)
        self.skipconv = conv3x3(inplanes, planes, stride=1)

    def forward(self, x):

        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        residual = self.skipconv(x)

        out += residual

        return out


## DownBlock
class DownsampleBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes):
        super(DownsampleBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, affine = affine_par)
        for i in self.bn1.parameters():
            i.requires_grad = False
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        # self.relu = nn.Tanh()
        self.conv1 = conv3x3(inplanes, planes, stride=2)
        self.bn2 = nn.BatchNorm2d(planes, affine = affine_par)
        for i in self.bn2.parameters():
            i.requires_grad = False
        self.conv2 = conv3x3(planes, planes, stride=1)
        self.skipconv = conv3x3(inplanes, planes, stride=2)

    def forward(self, x):

        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        residual = self.skipconv(x)

        out += residual

        return out


## UpBlock
class UpsampleBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes):
        super(UpsampleBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, affine = affine_par)
        for i in self.bn1.parameters():
            i.requires_grad = False
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        # self.relu = nn.Tanh()
        self.conv1 = nn.ConvTranspose2d(inplanes, planes, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(planes, affine = affine_par)
        for i in self.bn2.parameters():
            i.requires_grad = False
        self.conv2 = conv3x3(planes, planes, stride=1)
        self.skipconv = nn.ConvTranspose2d(inplanes, planes, kernel_size=3, stride=2, padding=1)

    def forward(self, x):

        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out, [2*x.size(2), 2*x.size(3)])

        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        residual = self.skipconv(x, [2*x.size(2), 2*x.size(3)])

        out += residual

        return out

## UpBlock
class ResizeBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        self.layer = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='area')

        x = self.layer(x)

        return x

class YCbCrHoloV2(nn.Module):
    def __init__(self, ):
        #self.inplanes = 16
        super(YCbCrHoloV2, self).__init__()     
        
        self.firstconv = nn.Conv2d(2, 24, kernel_size=3, stride=1, padding=1)
        
        self.downlayer1 = DownsampleBlock(24, 24)
        self.resizelayer1 = ResizeBlock(2, 24, 0.25)
        # self.skip1 = ResBlock(32, 16)
        
        self.downlayer2 = DownsampleBlock(24, 24)
        # self.skip2 = ResBlock(48, 24)
        
        self.downlayer3 = DownsampleBlock(48, 48)
        self.skip3 = ResBlock(48, 24)
        
        self.downlayer4 = DownsampleBlock(48, 48)
        self.skip4 = ResBlock(48, 24)
        
        self.downlayer5 = DownsampleBlock(48, 48)
        self.skip5 = ResBlock(48, 24)
        
        self.downlayer6 = DownsampleBlock(48, 48)
        self.skip6 = ResBlock(48, 24)
        
        self.downlayer7 = DownsampleBlock(48, 48)
        self.skip7 = ResBlock(48, 24)
        
        self.uplayer7 = UpsampleBlock(48, 24)
        self.uplayer6 = UpsampleBlock(48, 24)
        self.uplayer5 = UpsampleBlock(48, 24)
        self.uplayer4 = UpsampleBlock(48, 24)
        self.uplayer3 = UpsampleBlock(48, 24)
        self.uplayer2 = UpsampleBlock(48, 24)
        self.uplayer1 = UpsampleBlock(24, 12)
        self.resizelayer2 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
	    
        self.lastconv = ResBlock(12, 12)
        self.output = nn.Sequential(nn.Conv2d(48, 24, kernel_size=3, stride=1, padding=1),
                                    ResBlock(24, 24))
        self.output1 = nn.Sequential(nn.Conv2d(24, 2, kernel_size=1, stride=1, padding=0),
                                     nn.Sigmoid())
        self.output2 = nn.Sequential(nn.Conv2d(24, 2, kernel_size=1, stride=1, padding=0),
                                     nn.Sigmoid())
        self.output3 = nn.Sequential(nn.Conv2d(12, 1, kernel_size=1, stride=1, padding=0),
                                     nn.Sigmoid())
        self.output4 = nn.Sequential(nn.Conv2d(12, 1, kernel_size=1, stride=1, padding=0),
                                     nn.Sigmoid())


    def forward(self, image, depth):
        
        z = torch.cat((depth, image), dim=1) # z: (N, 4, H, W) → [D, Y, Cb, Cr]
        dy = z[:, 0:2, :, :] # dy: (N, 2, H, W) → [D, Y]
        cbcr = z[:, 2:4, :, :] # cbcr: (N, 2, H, W) → [Cb, Cr]
        x = self.firstconv(dy)
        
        xdown1 = self.downlayer1(x)
        # xskip1 = self.skip1(x)
        
        xdown2 = self.downlayer2(xdown1)
        xresize1 = self.resizelayer1(cbcr)
        xcat1 = torch.cat((xdown2, xresize1), dim=1)
        # xskip2 = self.skip2(xcat1)
        
        xdown3 = self.downlayer3(xcat1)
        xskip3 = self.skip3(xcat1)
        
        xdown4 = self.downlayer4(xdown3)
        xskip4 = self.skip4(xdown3)
        
        xdown5 = self.downlayer5(xdown4)
        xskip5 = self.skip5(xdown4)
        
        xdown6 = self.downlayer6(xdown5)
        xskip6 = self.skip6(xdown5)
        
        xdown7 = self.downlayer7(xdown6)
        xskip7 = self.skip7(xdown6)
        
        
        xup7 = self.uplayer7(xdown7)
        xup7 = torch.cat((xup7, xskip7), dim=1)
        
        xup6 = self.uplayer6(xup7)
        xup6 = torch.cat((xup6, xskip6), dim=1)
        
        xup5 = self.uplayer5(xup6)
        xup5 = torch.cat((xup5, xskip5), dim=1)
        
        xup4 = self.uplayer4(xup5)
        xup4 = torch.cat((xup4, xskip4), dim=1)
        
        xup3 = self.uplayer3(xup4)
        xup3 = torch.cat((xup3, xskip3), dim=1)
        
        outcbcr = self.output(xup3)
        outcbcra = self.output1(outcbcr)
        outcbcrp = self.output2(outcbcr) 
        
        xup2 = self.uplayer2(xup3)
        # xup2 = torch.cat((xup2, xskip2), dim=1)
        
        xup1 = self.uplayer1(xup2)
        
        # xup1 = torch.cat((xup1, xskip1), dim=1)
        reconstructed_phase = self.lastconv(xup1)
        # reconstructed_phase = xup1
        outya = self.output3(reconstructed_phase)
        outyp = self.output4(reconstructed_phase)
        
        outcbcra = self.resizelayer2(outcbcra)
        outcbcrp = self.resizelayer2(outcbcrp)
        outa = torch.cat((outya, outcbcra), dim=1)
        outp = torch.cat((outyp, outcbcrp), dim=1)
        
        return outa, outp



