import math
import numpy as np
import os

import torch
from torch.distributions import Normal


def extract_expert_data(root, npyfile):
    data = np.load(os.path.join(root, npyfile))
    data = data[:,[*range(0,data.shape[1],5)],:-4]
    state = torch.from_numpy(data[:, :10])
    traj = torch.from_numpy(data[:, 10:,:2])
    return state.float(),traj[:,1:,:2].float()

def get_action(muX ,muY ,stdX ,stdY):
    actionX = torch.normal(muX, stdX).unsqueeze(-1)
    actionY = torch.normal(muY, stdY).unsqueeze(-1)
    action = torch.cat((actionX,actionY),-1)
    action = action.data.cpu().numpy()
    return action

def get_action_prod(y_pred):

    result = []
    for y_p_batch in y_pred:
      result_batch = []
      for y_p in y_p_batch:

        muX = y_p[0].item()
        muY = y_p[1].item()
        sigX = y_p[2].item()
        sigY = y_p[3].item()
        rho = y_p[4].item()

        cov_matrix = [[sigX**2, rho * sigX * sigY],
                      [rho * sigX * sigY, sigY**2]]
        L, D = torch.linalg.cholesky(cov_matrix)
        z1 = Normal(0, 1).rsample()
        z2 = Normal(0, 1).rsample()
        x = muX + L[0, 0] * z1 + L[0, 1] * z2
        y = muY + L[1, 0] * z1 + L[1, 1] * z2

        result_batch.append([x,y])
      result.append(result_batch)
    return torch.Tensor(result)

def get_entropy(mu, std):
    dist = Normal(mu.cpu(), std.cpu())
    entropy = dist.entropy().sum()
    return entropy

def log_prob_density(x, mu, std):
    diff = x - mu.cpu()
    squared_diff = diff.pow(2)
    variance = std.cpu().pow(2)
    log_prob_density = -squared_diff / (2 * variance) - 0.5 * math.log(2 * math.pi)
    return torch.tensor([i.sum().detach().cpu().tolist() for i in log_prob_density])
    # return log_prob_density.sum(1, keepdim=True) 

def get_y_mask(size) -> torch.tensor:
    mask = torch.tril(torch.ones(size, size) == 1) 
    mask = mask.float()
    mask = mask.masked_fill(mask == 0, float('-inf')) 
    mask = mask.masked_fill(mask == 1, float(0.0))

    return mask


def get_reward(discrim, state, action ,device):
    state = torch.Tensor(state)
    action = torch.Tensor(action)
    dis = discrim(state.to(device),action.to(device))
    with torch.no_grad():
        return -math.log(dis[0].item())

def save_checkpoint(state, filename):
    torch.save(state, filename)


def get_gae(rewards, masks, values, args):
    rewards = torch.Tensor(rewards)
    masks = torch.Tensor(masks)
    returns = torch.zeros_like(rewards)
    advants = torch.zeros_like(rewards)
    
    running_returns = 0
    previous_value = 0
    running_advants = 0

    for t in reversed(range(0, len(rewards))):
        running_returns = rewards[t] + (args.gamma * running_returns * masks[t])
        returns[t] = running_returns

        running_delta = rewards[t] + (args.gamma * previous_value * masks[t]) - \
                                        values.data[t]
        previous_value = values.data[t]
        
        running_advants = running_delta + (args.gamma * args.lamda * \
                                            running_advants * masks[t])
        advants[t] = running_advants

    advants = (advants - advants.mean()) / advants.std()
    return returns, advants

def surrogate_loss(actor, advants, states,tgt_input, old_policy, actions,device):
    muX ,muY ,stdX ,stdY = actor(states.to(device),torch.Tensor(tgt_input).to(device),get_y_mask(tgt_input.shape[1]).to(device))

    muX = muX.unsqueeze(-1)
    muY = muY.unsqueeze(-1)

    stdX = stdX.unsqueeze(-1)
    stdY = stdY.unsqueeze(-1)

    mu = torch.cat((muX,muY),-1)
    std = torch.cat((stdX,stdY),-1)

    new_policy = log_prob_density(actions, mu, std).unsqueeze(-1)
    old_policy = old_policy

    

    ratio = torch.exp(new_policy - old_policy)

    # print(old_policy.shape , ratio.shape , new_policy.shape)
    surrogate_loss = ratio * advants
    entropy = get_entropy(mu, std)

    return surrogate_loss, ratio, entropy


def NLL_loss(y_pred, y_gt):
        muX = y_pred[:,:,0]
        muY = y_pred[:,:,1]
        sigX = y_pred[:,:,2]
        sigY = y_pred[:,:,3]
        rho = y_pred[:,:,4]
        ohr = torch.pow(1-torch.pow(rho,2),-0.5)
        x = y_gt[:,:, 0]
        y = y_gt[:,:, 1]

        z = torch.pow(sigX,-2)*torch.pow(x-muX,2) + torch.pow(sigY,-2)*torch.pow(y-muY,2) - 2*rho*torch.pow(sigX,-1)*torch.pow(sigY, -1)*(x-muX)*(y-muY)
        denom = torch.log((1/(2*math.pi))*torch.pow(sigX,-1)*torch.pow(sigY,-1)*ohr)
        nll = -1*(denom - 0.5*torch.pow(ohr,2)*z)
        lossVal = torch.sum(nll)/np.prod(y.shape)

        return lossVal