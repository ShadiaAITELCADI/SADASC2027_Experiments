import torch
import copy
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch.optim as optim
from options import args_parser
from Entities.fog import Fog
from Entities.cloud import Cloud
from models.modelcom import CNN
from Algorithms.mnist import get_mnist_distribution
from Algorithms.usps import get_usps_distribution
from Algorithms.svhn import get_svhn_distribution
from Algorithms.mnistm import get_mnistm_distribution
from Algorithms.emnist import get_emnist_distribution
from data.data_saving import (
    load_train_test_dataloaders, save__statistics,
    save_train_test_dataloaders, plot_distribution
)

args = args_parser()
loss_fn = torch.nn.CrossEntropyLoss()
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
print("Starting FedAVG framework...")

fogs = []

# ------------------------------------------------------------------
# Fog 1 : MNIST
# ------------------------------------------------------------------
args.dataset = 'mnist'
folder = "../data/mnist_data_dirichlet"
if not os.path.exists(folder):
    os.makedirs(folder)
    train_loaders1, test_loaders1, _, _ = get_mnist_distribution(
        type="dirichlet", n_samples_train=200, n_samples_test=100,
        n_clients=10, batch_size=32, shuffle=True, alpha=0.5
    )
    save__statistics(train_loaders1, test_loaders1, n_clients=10,
                     file_path=folder + "/mnist_summary_2.xlsx")
    save_train_test_dataloaders(train_loaders1, test_loaders1, folder)
    plot_distribution(folder + "/mnist_summary_2.xlsx",
                      save_path=folder + "/mnist_summary_2.png",
                      dataset_name="MNIST")
else:
    print("Data already exists")
    train_loaders1, test_loaders1 = load_train_test_dataloaders(folder)

model_mnist = CNN(1).to(device)
optimizer_mnist = optim.SGD(model_mnist.parameters(),
                            lr=args.lr, momentum=args.momentum)
fog_1 = Fog(1, model_mnist,
            [(train_loaders1[i], test_loaders1[i]) for i in range(args.num_users)],
            optimizer_mnist, loss_fn, copy.deepcopy(args), 'Fed_avg')
fogs.append(fog_1)

# ------------------------------------------------------------------
# Fog 2 : USPS
# ------------------------------------------------------------------
args.dataset = 'usps'
usps_directory = "../data/usps_data_dirichlet"
if not os.path.exists(usps_directory):
    os.makedirs(usps_directory)
    train_loaders2, test_loaders2, _, _ = get_usps_distribution(
        type="dirichlet", n_samples_train=200, n_samples_test=100,
        n_clients=10, batch_size=32, shuffle=True, alpha=0.5
    )
    save__statistics(train_loaders2, test_loaders2, n_clients=10,
                     file_path=usps_directory + "/usps_summary_2.xlsx")
    save_train_test_dataloaders(train_loaders2, test_loaders2, usps_directory)
    plot_distribution(usps_directory + "/usps_summary_2.xlsx",
                      save_path=usps_directory + "/usps_summary_2.png",
                      dataset_name="USPS")
else:
    print("Data already exists")
    train_loaders2, test_loaders2 = load_train_test_dataloaders(usps_directory)

model_usps = CNN(1).to(device)
optimizer_usps = optim.SGD(model_usps.parameters(),
                           lr=args.lr, momentum=args.momentum)
fog_2 = Fog(2, model_usps,
            [(train_loaders2[i], test_loaders2[i]) for i in range(args.num_users)],
            optimizer_usps, loss_fn, copy.deepcopy(args), 'Fed_avg')
fogs.append(fog_2)

# ------------------------------------------------------------------
# Fog 3 : SVHN
# ------------------------------------------------------------------
args.dataset = 'svhn'
svhn_directory = '../data/svhn_data_dirichlet'
if not os.path.exists(svhn_directory):
    os.makedirs(svhn_directory)
    train_loaders3, test_loaders3, _, _ = get_svhn_distribution(
        type="dirichlet", n_samples_train=200, n_samples_test=100,
        n_clients=10, batch_size=32, shuffle=True, alpha=0.5
    )
    save__statistics(train_loaders3, test_loaders3, n_clients=10,
                     file_path=svhn_directory + "/svhn_summary_2.xlsx")
    save_train_test_dataloaders(train_loaders3, test_loaders3, svhn_directory)
    plot_distribution(svhn_directory + "/svhn_summary_2.xlsx",
                      save_path=svhn_directory + "/svhn_summary_2.png",
                      dataset_name="SVHN")
else:
    print("Data already exists")
    train_loaders3, test_loaders3 = load_train_test_dataloaders(svhn_directory)

model_svhn = CNN(3, 'svhn').to(device)
optimizer_svhn = optim.SGD(model_svhn.parameters(),
                           lr=args.lr, momentum=args.momentum)
fog_3 = Fog(3, model_svhn,
            [(train_loaders3[i], test_loaders3[i]) for i in range(args.num_users)],
            optimizer_svhn, loss_fn, copy.deepcopy(args), 'Fed_avg')
fogs.append(fog_3)

# ------------------------------------------------------------------
# Fog 4 : MNISTM
# ------------------------------------------------------------------
args.dataset = 'mnistm'
mnistm_directory = "../data/mnistm_data_dirichlet"
if not os.path.exists(mnistm_directory):
    os.makedirs(mnistm_directory)
    train_loaders4, test_loaders4, _, _ = get_mnistm_distribution(
        type="dirichlet", n_samples_train=200, n_samples_test=100,
        n_clients=10, batch_size=32, shuffle=True, alpha=0.5
    )
    save__statistics(train_loaders4, test_loaders4, n_clients=10,
                     file_path=mnistm_directory + "/mnistm_summary_2.xlsx")
    save_train_test_dataloaders(train_loaders4, test_loaders4, mnistm_directory)
    plot_distribution(mnistm_directory + "/mnistm_summary_2.xlsx",
                      save_path=mnistm_directory + "/mnistm_summary_2.png",
                      dataset_name="MNISTM")
else:
    print("Data already exists")
    train_loaders4, test_loaders4 = load_train_test_dataloaders(mnistm_directory)

model_mnistm = CNN(3).to(device)
optimizer_mnistm = optim.SGD(model_mnistm.parameters(),
                             lr=args.lr, momentum=args.momentum)
fog_4 = Fog(4, model_mnistm,
            [(train_loaders4[i], test_loaders4[i]) for i in range(args.num_users)],
            optimizer_mnistm, loss_fn, copy.deepcopy(args), 'Fed_avg')
fogs.append(fog_4)

# ------------------------------------------------------------------
# Fog 5 : EMNIST
# ------------------------------------------------------------------
args.dataset = 'emnist'
emnist_directory = "../data/emnist_data_dirichlet"
if not os.path.exists(emnist_directory):
    os.makedirs(emnist_directory)
    train_loaders5, test_loaders5, _, _ = get_emnist_distribution(
        type="dirichlet", n_samples_train=200, n_samples_test=100,
        n_clients=10, batch_size=32, shuffle=True, alpha=0.5
    )
    save__statistics(train_loaders5, test_loaders5, n_clients=10,
                     file_path=emnist_directory + "/emnist_summary_2.xlsx")
    save_train_test_dataloaders(train_loaders5, test_loaders5, emnist_directory)
    plot_distribution(emnist_directory + "/emnist_summary_2.xlsx",
                      save_path=emnist_directory + "/emnist_summary_2.png",
                      dataset_name="EMNIST")
else:
    print("Data already exists")
    train_loaders5, test_loaders5 = load_train_test_dataloaders(emnist_directory)

model_emnist = CNN(1).to(device)
optimizer_emnist = optim.SGD(model_emnist.parameters(),
                             lr=args.lr, momentum=args.momentum)
fog_5 = Fog(5, model_emnist,
            [(train_loaders5[i], test_loaders5[i]) for i in range(args.num_users)],
            optimizer_emnist, loss_fn, copy.deepcopy(args), 'Fed_avg')
fogs.append(fog_5)

# ------------------------------------------------------------------
# Cloud — global_model defined before Cloud is created
# ------------------------------------------------------------------
global_model = CNN(1).to(device)
cloud = Cloud(cloud_id=0, model=global_model, args=args)

# ------------------------------------------------------------------
# Training loop — run each fog then push its final state to Cloud
# ------------------------------------------------------------------

for idx, fog in enumerate(fogs):
    print(f"Starting FedAvg for Fog {fog.id}")
    fog.federated_training()
    print(f"Completed FedAvg for Fog {fog.id}")
    
    reasoning_state = getattr(fog, 'last_reasoning_state', {})
    cloud.receive_from_fog(
        theta_next=fog.global_model.state_dict(),
        reasoning_state=reasoning_state,
        round_num=fog.id  # use fog id to distinguish
    )
# ------------------------------------------------------------------
# Final cloud summary
# ------------------------------------------------------------------
cloud.generate_final_summary("FedAvg")
print("FedAvg training completed for all Fogs.")