import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim
from PIL import Image


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# Dataset yükleme

train_dataset = datasets.ImageFolder(
    "dataset/train",
    transform=transform
)

test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)



# CNN Modeli
# Amaç: araç görüntüsünü analiz ederekambulance / normal sınıflandırması yapmak.

class AmbulanceCNN(nn.Module):

    def __init__(self):
        super(AmbulanceCNN, self).__init__()

        self.conv_layers = nn.Sequential(

            # 1. Conv katmanı
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 2. Conv katmanı
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 3. Conv katmanı
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(

            # Çok boyutlu feature map'i düzleştirir.
            nn.Flatten(),

            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),

            # Çıkış:
            # 2 sınıf
            # ambulance / normal
            nn.Linear(128, 2)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x


def predict_ambulance(image_path):

    # Model test moduna alınır.
    model.eval()

    # Görüntü yüklenir.
    image = Image.open(image_path).convert("RGB")

    # Transform uygulanır.
    image = transform(image)

    # Batch boyutu eklenir.
    image = image.unsqueeze(0)

    # Gradient hesaplanmadan tahmin yapılır.
    with torch.no_grad():

        outputs = model(image)

        # En yüksek olasılığa sahip sınıf seçilir.
        _, predicted = torch.max(outputs, 1)

    # Tahmin edilen sınıf adı alınır.
    class_name = train_dataset.classes[predicted.item()]

    return class_name

if __name__ == "__main__":

    model = AmbulanceCNN()

    criterion = nn.CrossEntropyLoss()


    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    print("CNN modeli hazır.")

    epochs = 5

    for epoch in range(epochs):

        # Model train moduna alınır.
        model.train()

        total_loss = 0

        for images, labels in train_loader:

            # Tahmin üret
            outputs = model(images)

            # Loss hesapla
            loss = criterion(outputs, labels)

            # Eski gradientleri temizle
            optimizer.zero_grad()

            # Backpropagation
            loss.backward()

            # Ağırlıkları güncelle
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {total_loss:.4f}"
        )

    print("Eğitim tamamlandı.")

    # -----------------------------------------------------
    # Model kaydet
    # -----------------------------------------------------
    torch.save(
        model.state_dict(),
        "ambulance_cnn_model.pth"
    )

    print("Model kaydedildi: ambulance_cnn_model.pth")

    # -----------------------------------------------------
    # Test tahmini
    # -----------------------------------------------------
    prediction = predict_ambulance(
        "dataset/test/ambulance/6BMVTMRRPT29.jpg"
    )

    print("Tahmin:", prediction)