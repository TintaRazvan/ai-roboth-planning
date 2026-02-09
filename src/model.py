import torch
import torch.nn as nn

class PathPlanningCNN(nn.Module):
    def __init__(self):
        super(PathPlanningCNN, self).__init__()
        
        
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        
        self.e1 = conv_block(3, 32)
        self.p1 = nn.MaxPool2d(2) # 64x64 -> 32x32
        
        self.e2 = conv_block(32, 64)
        self.p2 = nn.MaxPool2d(2) # 32x32 -> 16x16
        
        self.e3 = conv_block(64, 128)
        self.p3 = nn.MaxPool2d(2) # 16x16 -> 8x8

       
        self.b = conv_block(128, 256)

        
        
        
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.d3 = conv_block(256, 128) 
        
        
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d2 = conv_block(128, 64)  
        
        # Nivelul 1
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d1 = conv_block(64, 32)   

        
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
       
        
        s1 = self.e1(x)
        s2 = self.e2(self.p1(s1))
        s3 = self.e3(self.p2(s2))
        
        
        b = self.b(self.p3(s3))
        
        
        up3 = self.up3(b)
        merge3 = torch.cat([up3, s3], dim=1)
        d3 = self.d3(merge3)
        
        
        up2 = self.up2(d3)
        merge2 = torch.cat([up2, s2], dim=1)
        d2 = self.d2(merge2)
        
       
        up1 = self.up1(d2)
        merge1 = torch.cat([up1, s1], dim=1)
        d1 = self.d1(merge1)
        
        
        return self.out(d1)