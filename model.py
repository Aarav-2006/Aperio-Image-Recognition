import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
 
class SimpleCnn(nn.Module):
    def __init__(self):
        super(SimpleCnn, self).__init__()
         
        #  Block 1
        self.conv1=nn.Conv2d(3,64,kernel_size=3,padding=1)
        self.bn1=nn.BatchNorm2d(64)
        self.conv2=nn.Conv2d(64,64,kernel_size=3,padding=1)
        self.bn2=nn.BatchNorm2d(64)
        self.pool=nn.MaxPool2d(2,2)
        self.drop1=nn.Dropout(0.2)

        
        #  Block 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.drop2=nn.Dropout(0.2)

        # Convolutional Block 3
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.drop3=nn.Dropout(0.3)
      
        self.gap=nn.AdaptiveAvgPool2d((1,1))

        self.fc1 = nn.Linear(256, 512)  
        self.dropout = nn.Dropout(0.5)      
        self.fc2 = nn.Linear(512, 10)       

    def forward(self, x):
        # Block 1
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.drop1(x)

        # Block 2
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = self.drop2(x)

        # Block 3
        x = torch.relu(self.bn5(self.conv5(x)))
        x = torch.relu(self.bn6(self.conv6(x)))
        x = self.pool(x)
        x=self.drop3(x)

        # Flatten before FC layers
        x=self.gap(x)
        x = x.view(-1, 256)

        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

