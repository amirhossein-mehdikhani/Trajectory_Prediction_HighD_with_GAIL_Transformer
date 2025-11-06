import torch
import torch.nn as nn
import math

class Actor(nn.Module):
  def __init__(self,input_dim , model_dim , encoder_head_num, encoder_ff_dim,encoder_layers_num, decoder_in_dim ,decoder_head_num, decoder_ff_dim,decoder_layers_num,trajectory_dens_dim,output_dim,drop_prob = 0.1):
    super(Actor, self).__init__()

    ''' 1. Positional encoder: '''
    self.positional_encoder = PositionalEncoding(dim_model=model_dim, dropout_p=drop_prob, max_len=100)

    ''' 2. Transformer Encoder: '''
    self.encoder_embedding = nn.Linear(input_dim, model_dim)
    encoder_layers = nn.TransformerEncoderLayer(model_dim, encoder_head_num, encoder_ff_dim, drop_prob, batch_first = True)
    self.transformer_encoder = nn.TransformerEncoder(encoder_layers, encoder_layers_num)

    ''' 3. Transformer Decoder: '''
    self.decoder_embedding = nn.Linear(decoder_in_dim, model_dim)
    decoder_layers = nn.TransformerDecoderLayer(model_dim, decoder_head_num, decoder_ff_dim, drop_prob, batch_first = True)
    self.transformer_decoder = nn.TransformerDecoder(decoder_layers, decoder_layers_num)


    ''' 5. Trajectory Output '''
    self.trajectory_fc_1 = nn.Linear(model_dim , trajectory_dens_dim)
    self.trajectory_fc_2 = nn.Linear(trajectory_dens_dim, output_dim)

    self.actv = nn.ReLU()

    
    self.trajectory_fc_2.weight.data.mul_(0.1)
    self.trajectory_fc_2.bias.data.mul_(0.0)




  def forward(self, x, y, y_mask):
    encoder_out = self.encoder_forward(x)
    muX ,muY ,stdX ,stdY = self.traj_decoder_forward(y, y_mask, encoder_out)
    return muX ,muY ,stdX ,stdY

  def encoder_forward(self,x):
    x = self.encoder_embedding(x)
    x = self.positional_encoder(x)
    encoder_out = self.transformer_encoder(x)
    return encoder_out

  def traj_decoder_forward(self,y, y_mask, encoder_out):
    y = self.decoder_embedding(y)
    y = self.positional_encoder(y)
    decoder_out = self.transformer_decoder(y, encoder_out, tgt_mask = y_mask)
    traj_pred = self.trajectory_fc_2(self.actv(self.trajectory_fc_1(decoder_out)))

    muX = traj_pred[:,:,0]
    muY = traj_pred[:,:,1]

    logstdX = torch.zeros_like(muX)
    logstdY = torch.zeros_like(muY)

    stdX = torch.exp(logstdX)
    stdY = torch.exp(logstdY)
    
    return muX ,muY ,stdX ,stdY



class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, dropout_p, max_len):
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)
        pos_encoding = torch.zeros(max_len, dim_model)
        positions_list = torch.arange(0, max_len, dtype=torch.float).view(-1, 1) # 0, 1, 2, 3, 4, 5
        division_term = torch.exp(torch.arange(0, dim_model, 2).float() * (-math.log(10000.0)) / dim_model) # 1000^(2i/dim_model)
        pos_encoding[:, 0::2] = torch.sin(positions_list * division_term)
        pos_encoding[:, 1::2] = torch.cos(positions_list * division_term)
        pos_encoding = pos_encoding.unsqueeze(0)
        self.register_buffer("pos_encoding",pos_encoding)

    def forward(self, token_embedding: torch.tensor) -> torch.tensor:
        return self.dropout(token_embedding + self.pos_encoding[:, :token_embedding.size(1), :])




class Critic(nn.Module):
    def __init__(self, input_dim,model_dim,encoder_head_num,encoder_ff_dim,encoder_layers_num, output_seq_len,input_seq_len ,drop_prob=0.1):
        super(Critic, self).__init__()

        self.fc1 = nn.Linear(input_seq_len*input_dim, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc4 = nn.Linear(1024, 512)
        self.fc5 = nn.Linear(512, 1)

        self.fc5.weight.data.mul_(0.1)
        self.fc5.bias.data.mul_(0.0)
      

    def forward(self, x):
        x = torch.relu(self.fc1(torch.flatten(x, start_dim=1)))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc4(x)) 
        v = self.fc5(x)
        return v

        

class Discriminator(nn.Module):
    def __init__(self, input_dim,model_dim, encoder_head_num, encoder_ff_dim, encoder_layers_num, input_seq_len,output_seq_len,output_dim, drop_prob=0.1):
        super(Discriminator, self).__init__()

        self.fc1 = nn.Linear(input_seq_len*input_dim+output_seq_len*2, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)

        self.fc4.weight.data.mul_(0.1)
        self.fc4.bias.data.mul_(0.0)
        

    def forward(self,state,action):

        xx = torch.flatten(state, start_dim=1)
        yy = torch.flatten(action, start_dim=1)

        x = torch.relu(self.fc1(torch.cat((xx,yy), -1)))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        prob = torch.sigmoid(self.fc4(x))
        return prob





# class Critic(nn.Module):
#     def __init__(self, input_dim,model_dim,encoder_head_num,encoder_ff_dim,encoder_layers_num, output_seq_len,input_seq_len ,drop_prob=0.1):
#         super(Critic, self).__init__()

#         self.positional_encoder = PositionalEncoding(dim_model=model_dim, dropout_p=drop_prob, max_len=100)

#         self.encoder_embedding = nn.Linear(input_dim, model_dim)
#         encoder_layers = nn.TransformerEncoderLayer(model_dim, encoder_head_num, encoder_ff_dim, drop_prob, batch_first = True)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layers, encoder_layers_num)

#         self.fc1 = nn.Linear(model_dim*10, 1)

#         self.fc1.weight.data.mul_(0.1)
#         self.fc1.bias.data.mul_(0.0)
      

#     def forward(self, x):
#         x = self.encoder_embedding(x)
#         x = self.positional_encoder(x)
#         encoder_out = self.transformer_encoder(x)
#         v = (self.fc1(torch.flatten(encoder_out, start_dim=1)))
#         return v

        

# class Discriminator(nn.Module):
#     def __init__(self, input_dim,model_dim, encoder_head_num, encoder_ff_dim, encoder_layers_num, input_seq_len,output_seq_len,output_dim, drop_prob=0.1):
#         super(Discriminator, self).__init__()

#         self.model_dim = model_dim
#         self.input_seq_len = input_seq_len

#         self.positional_encoder = PositionalEncoding(dim_model=model_dim*2, dropout_p=drop_prob, max_len=100)

#         self.encoder_state_embedding = nn.Linear(input_dim, model_dim)
#         self.encoder_action_embedding = nn.Linear(output_seq_len*output_dim, input_seq_len*model_dim)

#         encoder_layers = nn.TransformerEncoderLayer(model_dim*2, encoder_head_num, encoder_ff_dim, drop_prob, batch_first = True)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layers, encoder_layers_num)

#         self.fc1 = nn.Linear(input_seq_len*model_dim*2, 1)
        

#     def forward(self,state,action):
#         st = self.encoder_state_embedding(state)
#         ac = self.encoder_action_embedding(torch.flatten(action, start_dim=1)).reshape([-1,self.input_seq_len,self.model_dim])
#         x = self.positional_encoder(torch.cat((st,ac),-1))  
#         encoder_out = self.transformer_encoder(x)
#         prob = torch.sigmoid(self.fc1(torch.flatten(encoder_out, start_dim=1)))
#         return prob

