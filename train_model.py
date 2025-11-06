import torch
import numpy as np
from utils.utils import *
from tqdm import tqdm



def train_discrim(discrim, memory, discrim_optim, demonstrations, device ,args):
    memory = np.array(memory, dtype=object) 
    states = np.vstack(memory[:, 0]) 
    actions = np.vstack(memory[:, 1])


    states = torch.Tensor(states)
    actions = torch.Tensor(actions)
        
    criterion = torch.nn.BCELoss()

    for _ in range(args.discrim_update_num):

        inputs = torch.Tensor(states)
        actions_samples = torch.Tensor(actions)
        demonstrations_state_samples = torch.Tensor(demonstrations[0])
        demonstrations_action_samples = torch.Tensor(demonstrations[1])

        learner = discrim(inputs.to(device), actions_samples.to(device))
        expert = discrim(demonstrations_state_samples.to(device),demonstrations_action_samples.to(device))
        discrim_loss = criterion(learner, torch.ones((inputs.shape[0], 1)).to(device)) + \
                        criterion(expert, torch.zeros((demonstrations_state_samples.shape[0], 1)).to(device))

        discrim_optim.zero_grad()
        discrim_loss.backward()
        discrim_optim.step()

    expert_acc = ((discrim(demonstrations_state_samples.to(device),demonstrations_action_samples.to(device)) < 0.5).float()).mean()
    learner_acc = ((discrim(inputs.to(device), actions_samples.to(device)) > 0.5).float()).mean()
    return discrim_loss , expert_acc , learner_acc


def train_actor_critic(actor, critic, memory, actor_critic_optim,device, args):
    memory = np.array(memory, dtype=object) 
    states = np.vstack(memory[:, 0]) 
    actions = np.vstack(memory[:, 1]) 
    rewards = list(memory[:, 2]) 
    masks = list(memory[:, 3])
    tgt_input = np.vstack(memory[:, 4])

    data_num =  states.shape[0]

    old_values = critic(torch.Tensor(states).to(device))
    
    returns, advants = get_gae(rewards, masks, old_values, args)

    muX ,muY ,stdX ,stdY = actor(torch.Tensor(states).to(device),torch.Tensor(tgt_input).to(device),get_y_mask(tgt_input.shape[1]).to(device))

    muX = muX.unsqueeze(-1)
    muY = muY.unsqueeze(-1)

    stdX = stdX.unsqueeze(-1)
    stdY = stdY.unsqueeze(-1)

    mu = torch.cat((muX,muY),-1)
    std = torch.cat((stdX,stdY),-1)

    old_policy = log_prob_density(torch.Tensor(actions), mu, std).unsqueeze(-1)

    print(old_policy.shape)


    criterion = torch.nn.MSELoss()

    actor_loss_1=0
    critic_loss_1=0


    for _ in range(args.actor_critic_update_num):

            
            inputs = torch.Tensor(states).to(device)
            tgt_input_batch = torch.Tensor(tgt_input)
            actions_samples = torch.Tensor(actions)
            returns_samples = returns.unsqueeze(1)
            advants_samples = advants.unsqueeze(1)
            oldvalue_samples = old_values.detach()
            
            values = critic(inputs)
            clipped_values = oldvalue_samples + \
                             torch.clamp(values - oldvalue_samples,
                                         -args.clip_param, 
                                         args.clip_param)
            critic_loss1 = criterion(clipped_values, returns_samples.to(device))
            critic_loss2 = criterion(values, returns_samples.to(device))
            critic_loss = torch.max(critic_loss1, critic_loss2).mean()

            loss, ratio, entropy = surrogate_loss(actor, 
                                                advants_samples, 
                                                inputs,
                                                tgt_input_batch,
                                                old_policy.detach(), 
                                                actions_samples,
                                                device)

            # print(inputs.shape,
            #       actions_samples.shape,
            #       returns_samples.shape,
            #       advants_samples.shape,
            #       oldvalue_samples.shape,
            #       loss.shape,
            #       ratio.shape,
            #       entropy)

            clipped_ratio = torch.clamp(ratio,
                                        1.0 - args.clip_param,
                                        1.0 + args.clip_param)
            clipped_loss = clipped_ratio * advants_samples
            actor_loss = -torch.min(loss, clipped_loss).mean()

            loss = actor_loss + 0.5 * critic_loss - 0.001 * entropy


            actor_loss_1 = actor_loss.item()
            critic_loss_1 = critic_loss.item()

            # print("actor_loss = {} , critic_loss = {}".format(actor_loss,critic_loss))

            
            actor_critic_optim.zero_grad()
            loss.backward()
            actor_critic_optim.step()

    return actor_loss_1 , critic_loss_1







    # criterion = torch.nn.MSELoss()
    # n = len(states)
    # arr = np.arange(n)
    # print("Actor_Critic")
    # for _ in range(args.actor_critic_update_num):
    #     np.random.shuffle(arr)

    #     for i in tqdm(range(n // args.batch_size)): 
    #         if data_num < args.batch_size * (i + 1):
    #             batch_index = arr[args.batch_size * i : args.batch_size * (i + 1)]
    #         else:
    #             batch_index = arr[args.batch_size * i : data_num]
    #         batch_index = torch.LongTensor(batch_index)
            
    #         inputs = torch.Tensor(states).to(device)[batch_index]
    #         tgt_input_batch = torch.Tensor(tgt_input)[batch_index]
    #         actions_samples = torch.Tensor(actions)[batch_index]
    #         returns_samples = returns.unsqueeze(1)[batch_index]
    #         advants_samples = advants.unsqueeze(1)[batch_index]
    #         oldvalue_samples = old_values[batch_index].detach()
            
    #         values = critic(inputs)
    #         clipped_values = oldvalue_samples + \
    #                          torch.clamp(values - oldvalue_samples,
    #                                      -args.clip_param, 
    #                                      args.clip_param)
    #         critic_loss1 = criterion(clipped_values, returns_samples.to(device))
    #         critic_loss2 = criterion(values, returns_samples.to(device))
    #         critic_loss = torch.max(critic_loss1, critic_loss2).mean()

    #         loss, ratio, entropy = surrogate_loss(actor, 
    #                                             advants_samples, 
    #                                             inputs,
    #                                             tgt_input_batch,
    #                                             old_policy.detach(), 
    #                                             actions_samples,
    #                                             batch_index,
    #                                             device)
    #         clipped_ratio = torch.clamp(ratio,
    #                                     1.0 - args.clip_param,
    #                                     1.0 + args.clip_param)
    #         clipped_loss = clipped_ratio * advants_samples
    #         actor_loss = -torch.min(loss, clipped_loss).mean()

    #         loss = actor_loss + 0.5 * critic_loss - 0.001 * entropy

            
    #         actor_critic_optim.zero_grad()
    #         loss.backward()
    #         actor_critic_optim.step()

            

