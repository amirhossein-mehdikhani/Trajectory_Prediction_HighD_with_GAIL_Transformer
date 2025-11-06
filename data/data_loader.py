import torch
import torch.utils.data as data

import numpy as np
import os

class TrajectoryDataset(data.Dataset):
    def __init__(self, root, npyfile):
        self.traj = self.loadData(root, npyfile)
        self.root = root

    def __getitem__(self, idx):

        x = torch.from_numpy(self.traj[idx, :10])
        y = torch.from_numpy(self.traj[idx, 10:])
        return x, y

    def __len__(self):
        return len(self.traj)

    def loadData(self ,root, npyfile):
        data = np.load(os.path.join(root, npyfile))
        data = data[:,[*range(0,data.shape[1],5)]]
        return data

def getLoader(root="", npyfile="" ,batch_size=64 ,num_workers=2):

    traj_dataset = TrajectoryDataset(root,npyfile)

    data_loader = data.DataLoader(
            dataset=traj_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers)

    return data_loader