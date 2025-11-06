import os
import argparse
import numpy as np
from collections import deque
from tqdm import tqdm

import torch
from torch import nn
import torch.optim as optim

from data.data_loader import getLoader
from utils.utils import *
from model import Actor, Critic, Discriminator
from train_model import train_actor_critic, train_discrim

parser = argparse.ArgumentParser(description='PyTorch GAIL')
parser.add_argument('--gamma', type=float, default=0.99, 
                    help='discounted factor (default: 0.99)')
parser.add_argument('--lamda', type=float, default=0.98, 
                    help='GAE hyper-parameter (default: 0.98)')
parser.add_argument('--hidden_size', type=int, default=256, 
                    help='hidden unit size of actor, critic and discrim networks (default: 100)')
parser.add_argument('--learning_rate', type=float, default=1e-3, 
                    help='learning rate of models (default: 3e-4)')
parser.add_argument('--l2_rate', type=float, default=1e-3, 
                    help='l2 regularizer coefficient (default: 1e-3)')
parser.add_argument('--clip_param', type=float, default=0.2, 
                    help='clipping parameter for PPO (default: 0.2)')
parser.add_argument('--discrim_update_num', type=int, default=2, 
                    help='update number of discriminator (default: 2)')
parser.add_argument('--actor_critic_update_num', type=int, default=10, 
                    help='update number of actor-critic (default: 10)')
parser.add_argument('--total_sample_size', type=int, default=2048, 
                    help='total sample size to collect before PPO update (default: 2048)')
parser.add_argument('--batch_size', type=int, default=1024, 
                    help='batch size to update (default: 64)')
parser.add_argument('--suspend_accu_exp', type=float, default=0.8,
                    help='accuracy for suspending discriminator about expert data (default: 0.8)')
parser.add_argument('--suspend_accu_gen', type=float, default=0.8,
                    help='accuracy for suspending discriminator about generated data (default: 0.8)')
parser.add_argument('--max_iter_num', type=int, default=10000,
                    help='maximal number of main iterations (default: 4000)')
parser.add_argument('--seed', type=int, default=500,
                    help='random seed (default: 500)')
parser.add_argument('--logdir', type=str, default='logs',
                    help='tensorboardx logs directory')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():

    data_loader = getLoader(root="/content/drive/MyDrive/Thesis/dataset/data/",npyfile="train.npy",batch_size=args.batch_size)

    dataiter = iter(data_loader)
    input_data, output_data = next(dataiter)
    input_shape = input_data.shape
    output_shape = output_data.shape

    num_actions = output_shape[1]*2


    input_dim = 18
    model_dim = 256

    encoder_head_num = 8
    encoder_ff_dim = 512
    encoder_layers_num = 3
    discrim_encoder_layers_num = 1
    critic_encoder_layers_num = 1

    decoder_in_dim = 2
    decoder_head_num = 8
    decoder_ff_dim = 512
    decoder_layers_num = 3
    trajectory_dens_dim = 512

    output_seq_len = 19
    input_seq_len = 10

    output_dim = 2



    print('state size:', input_dim) 
    print('action size:', output_dim)
    print('batch_size:', args.batch_size)


    actor = Actor(input_dim ,
                  model_dim ,
                  encoder_head_num,
                  encoder_ff_dim,
                  encoder_layers_num,
                  decoder_in_dim ,
                  decoder_head_num,
                  decoder_ff_dim,
                  decoder_layers_num,
                  trajectory_dens_dim,
                  output_dim).to(device)

    critic = Critic(input_dim,
                    model_dim,
                    encoder_head_num,
                    encoder_ff_dim,
                    critic_encoder_layers_num,
                    output_seq_len,
                    input_seq_len).to(device)
                    
    discrim = Discriminator(input_dim,
                            model_dim, 
                            encoder_head_num, 
                            encoder_ff_dim, 
                            discrim_encoder_layers_num, 
                            input_seq_len,
                            output_seq_len,
                            output_dim).to(device)


    discrim_optim = optim.Adam(discrim.parameters(), lr=args.l2_rate)

    actor_critic_optim = optim.Adam([
                        {'params': actor.parameters(), 'lr': args.learning_rate},
                        {'params': critic.parameters(), 'lr': args.learning_rate}
                    ])
    
    train_discrim_flag = True

    criterion = nn.MSELoss()

    # saved_ckpt_path = os.path.join("/content/mod.pth")
    # ckpt = torch.load(saved_ckpt_path)
    # actor.load_state_dict(ckpt)

    demonstrations = extract_expert_data(root="/content/drive/MyDrive/Thesis/dataset/data/",npyfile="train.npy")

    for epis in range(args.max_iter_num):

        scores = []
        scores1 = []
        ac_loss = []

        actor_loss=[]
        critic_loss=[]

        for input_traj_batch, output_traj_batch in tqdm(data_loader):
            actor.eval()
            critic.eval()
            discrim.eval()

            memory = deque()

            ss = 0

            

            for src , tgt in zip(input_traj_batch,output_traj_batch):
                src = src.float().unsqueeze(0)
                tgt = tgt.float().unsqueeze(0)
                score = 0

                tgt_input = tgt[:,:-1,:2]

                tgt_out = tgt[:,1:, :2]

                muX ,muY ,stdX ,stdY = actor(src.to(device),tgt_input.to(device),get_y_mask(tgt_input.shape[1]).to(device))

                action = get_action(muX ,muY ,stdX ,stdY)

                one_action_loss = criterion(torch.flatten(torch.Tensor(action).to(device)), torch.flatten(tgt_out.to(device), start_dim=1)).detach().cpu().numpy()

                ac_loss.append(one_action_loss)

                # loss.append(criterion(torch.flatten(torch.Tensor(torch.cat((muX.to(device),muY.to(device)),-1)), start_dim=1), torch.flatten(tgt_out.to(device), start_dim=1)).detach().cpu().numpy())

                irl_reward = get_reward(discrim, src, action,device)

                if one_action_loss < 0.007:
                  mask = 0
                else:
                  mask = 1

                memory.append([src.detach().cpu().numpy(), action, irl_reward, mask ,tgt_input.cpu()])

                scores.append(irl_reward)
                ss += irl_reward

            scores1.append(ss)
    
    
            discrim.train()
            actor.train()
            critic.train()
            

            if train_discrim_flag:
                des_loss , expert_acc , learner_acc = train_discrim(discrim, memory, discrim_optim, demonstrations,device, args)
                print("Expert: {} | Learner: {} | Loss: {:.2f}".format(expert_acc * 100, learner_acc * 100, des_loss))
                if expert_acc > args.suspend_accu_exp and learner_acc > args.suspend_accu_gen:
                    train_discrim_flag = False
    
            actor_loss_1,critic_loss_1 = train_actor_critic(actor, critic, memory, actor_critic_optim,device, args)

            actor_loss.append(actor_loss_1),critic_loss.append(critic_loss_1)


        score_avg = np.mean(scores)
        print(np.mean(ac_loss))
        print('\n{} episode score is {:.2f}   {}'.format(epis, score_avg, np.mean(scores1)))
        print("actor_loss = {} , critic_loss = {}".format(np.mean(actor_loss),np.mean(critic_loss)))

        if epis % 1000 == 0 :
          torch.save(actor.state_dict(), "model/actor.pth")
          torch.save(critic.state_dict(), "model/critic.pth")
          torch.save(discrim.state_dict(), "model/discrim.pth")


if __name__=="__main__":
    main()


