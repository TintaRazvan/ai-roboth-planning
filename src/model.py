import torch
import torch.nn as nn

class PathPlanningCNN(nn.Module):
    def __init__(self):
        super(PathPlanningCNN, self).__init__()
        
        # Funcție utilitară pentru a crea un bloc de convoluție dublă
        # Fiecare bloc: Convoluție -> Batch Normalization -> ReLU -> Convoluție -> BatchNorm -> ReLU
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        # --- ENCODER (Contractare) ---
        # Stratul de intrare acceptă 3 canale (RGB)
        # Canal 0 (R): Obstacole, Canal 1 (G): Start, Canal 2 (B): Goal
        self.e1 = conv_block(3, 32)
        self.p1 = nn.MaxPool2d(2) # 64x64 -> 32x32
        
        self.e2 = conv_block(32, 64)
        self.p2 = nn.MaxPool2d(2) # 32x32 -> 16x16
        
        self.e3 = conv_block(64, 128)
        self.p3 = nn.MaxPool2d(2) # 16x16 -> 8x8

        # --- BOTTLENECK (Baza rețelei) ---
        self.b = conv_block(128, 256)

        # --- DECODER (Expansiune cu Skip Connections) ---
        # Folosim ConvTranspose2d pentru upsampling
        
        # Nivelul 3
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.d3 = conv_block(256, 128) # 128 (de la up) + 128 (de la encoder e3)
        
        # Nivelul 2
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d2 = conv_block(128, 64)  # 64 (de la up) + 64 (de la encoder e2)
        
        # Nivelul 1
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d1 = conv_block(64, 32)   # 32 (de la up) + 32 (de la encoder e1)

        # Stratul final de ieșire (1 canal pentru masca drumului)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        """
        Logica de propagare înainte.
        Concatenăm rezultatele din encoder cu cele din decoder pentru a păstra rezoluția spațială.
        """
        # Encoder
        s1 = self.e1(x)
        s2 = self.e2(self.p1(s1))
        s3 = self.e3(self.p2(s2))
        
        # Bottleneck
        b = self.b(self.p3(s3))
        
        # Decoder cu Skip Connections
        # Nivel 3
        up3 = self.up3(b)
        merge3 = torch.cat([up3, s3], dim=1)
        d3 = self.d3(merge3)
        
        # Nivel 2
        up2 = self.up2(d3)
        merge2 = torch.cat([up2, s2], dim=1)
        d2 = self.d2(merge2)
        
        # Nivel 1
        up1 = self.up1(d2)
        merge1 = torch.cat([up1, s1], dim=1)
        d1 = self.d1(merge1)
        
        # Ieșire (logits)
        return self.out(d1)