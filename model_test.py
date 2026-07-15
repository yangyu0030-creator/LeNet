import torch
from torchvision.datasets import FashionMNIST
import torchvision
import torch.utils.data as Data
from torchvision import transforms
from model import LeNet

def test_data_process():
    test_data = FashionMNIST(root='./data',
                              train=False,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
                              download=True)

    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,
                                       shuffle=True,
                                       num_workers=2)

    return test_dataloader

def test_model_process(model, test_dataloader):

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)

    test_acc = 0.0
    test_num = 0
    test_corrects = 0

    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            model.eval()

            output = model(test_data_x)
            pre_label = torch.argmax(output, dim=1)

            test_corrects += torch.sum(pre_label == test_data_y)
            test_num += test_data_x.size(0)

    test_acc = test_corrects / test_num
    print("测试准确率：", test_acc.item())

if __name__ == "__main__":
    LeNet = LeNet()
    LeNet.load_state_dict(torch.load("model.pth"))

    test_dataloader = test_data_process()
    test_model_process(LeNet, test_dataloader)

