import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pytorch_lightning as pl

class DeepONet(nn.Module):
    def __init__(self, param):
        super().__init__()

        self.branch_net_Linear = nn.Sequential(
            nn.Linear(in_features=param["dim_input_branch_features"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # Trunk Net: Time coordinates
        self.trunk_net = nn.Sequential(
            nn.Linear(in_features=param["dim_input_trunk_features"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )


        # Output decoder (attitude + angular velocity)
        self.decoder = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_size"]),
          )
        

    def forward(self, branch_input, trunk_input):

        branch_feat = self.branch_net_Linear(branch_input)
        trunk_feat = self.trunk_net(trunk_input)

        combined = torch.einsum('btf,btf->btf',
                        branch_feat,
                        trunk_feat)

        output = self.decoder(combined)

        return output  # Shape: (batch_size, collocation_points, output_size)
    
class S_DeepONet(nn.Module):
    def __init__(self, param):
        super().__init__()

        self.rnn_layer = nn.LSTM(input_size=param["dim_input_branch_features"], hidden_size=param["hidden_size"], num_layers=param["num_layers_rnn"], batch_first=True, bidirectional=False)

        self.branch_net_Linear = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # Trunk Net: Time coordinates
        self.trunk_net = nn.Sequential(
            nn.Linear(in_features=param["dim_input_trunk_features"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # Output decoder (attitude + angular velocity)
        self.decoder = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_size"]),
          )
        

    def forward(self, branch_input, trunk_input, lengths_input):

        input_data_pack = pack_padded_sequence(branch_input, lengths=lengths_input.cpu(), batch_first=True, enforce_sorted=False)
        branch_feat, _ = self.rnn_layer(input_data_pack)
        output_rnn, _ = pad_packed_sequence(branch_feat, batch_first=True, total_length=branch_input.shape[1])

        branch_feat = self.branch_net_Linear(output_rnn)
        trunk_feat = self.trunk_net(trunk_input)

        combined = torch.einsum('btf,btf->btf',
                        branch_feat,
                        trunk_feat)

        output = self.decoder(combined)

        return output  # Shape: (batch_size, collocation_points, output_size)


class DeepONet_divided(nn.Module):
    def __init__(self, param):
        super().__init__()

        self.branch_net_Linear_1 = nn.Sequential(
            nn.Linear(in_features=param["input_len_seq"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # self.bias_1 = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(0.0)) for _ in range(param["hidden_size"])])

        self.branch_net_Linear_2 = nn.Sequential(
            nn.Linear(in_features=param["input_len_seq"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # self.bias_2 = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(0.0)) for _ in range(param["hidden_size"])])

        self.branch_net_Linear_3 = nn.Sequential(
            nn.Linear(in_features=param["input_len_seq"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        # self.bias_3 = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(0.0)) for _ in range(param["hidden_size"])])

        # Trunk Net: Time coordinates
        self.trunk_net_1 = nn.Sequential(
            nn.Linear(in_features=param["input_len_seq"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )

        self.trunk_net_2 = nn.Sequential(
            nn.Linear(in_features=param["input_len_seq"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
        )
        
        # Output decoder (attitude + angular velocity)
        self.decoder_1 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )
        
        self.decoder_2 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )
        
        self.decoder_3 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )
        
        self.decoder_4 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )
        
        self.decoder_5 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )
        
        self.decoder_6 = nn.Sequential(
            nn.Linear(in_features=param["hidden_size"], out_features=param["hidden_size"]),
            nn.ReLU(),
            nn.Linear(in_features=param["hidden_size"], out_features=param["output_length"]),
          )

    def forward(self, branch_input, trunk_input):

        branch_feat_1 = self.branch_net_Linear_1(branch_input[:,:,0])  # Use the last hidden state
        branch_feat_2 = self.branch_net_Linear_2(branch_input[:,:,1])  # Use the last hidden state
        branch_feat_3 = self.branch_net_Linear_3(branch_input[:,:,2])  # Use the last hidden state

        trunk_feat_1 = self.trunk_net_1(trunk_input[:,:,0])
        trunk_feat_2 = self.trunk_net_2(trunk_input[:,:,1])

        # bias_1 = torch.stack([b for b in self.bias_1])
        # bias_2 = torch.stack([b for b in self.bias_2])
        # bias_3 = torch.stack([b for b in self.bias_3])

        # combined = branch_feat_1 * branch_feat_2 * branch_feat_3 * trunk_feat_1 * trunk_feat_2 # Element-wise product
        combined = torch.einsum('bt,bt,bt,bt,bt->bt',
                        branch_feat_1,
                        branch_feat_2,
                        branch_feat_3,
                        trunk_feat_1,
                        trunk_feat_2) # Einstein summation

        output_mrp1 = self.decoder_1(combined)
        output_mrp2 = self.decoder_2(combined)
        output_mrp3 = self.decoder_3(combined)
        output_om1 = self.decoder_4(combined)
        output_om2 = self.decoder_5(combined)
        output_om3 = self.decoder_6(combined)
        
        output = torch.stack((output_mrp1, output_mrp2, output_mrp3, output_om1, output_om2, output_om3), dim=2)

        return output  # Shape: (batch_size, collocation_points, output_size)


    # BACKUP convo-deepONet
        # self.branch_Conv = nn.Sequential(
        #     nn.Conv1d(param['dim_input_branch_features'], 512, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(512),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Conv1d(512, 512, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(512),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(512, 256, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(256, 256, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(256, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        # )

        # self.trunk_net = nn.Sequential(
        #     nn.Conv1d(param['dim_input_trunk_features'], 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        # ) 

        #     # Decoder: maps back to output size per timestep
        # self.decoder_q = nn.Sequential(
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
        #                 kernel_size=5, stride=1, padding='same'),
        #     nn.ReLU(),
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
        #                 kernel_size=3, stride=1, padding='same')
        # )

        #     # Decoder: maps back to output size per timestep
        # self.decoder_w = nn.Sequential(
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
        #                 kernel_size=5, stride=1, padding='same'),
        #     nn.ReLU(),
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
        #                 kernel_size=3, stride=1, padding='same')
        # )


        # backup convo-deepONet
        # self.branch_Conv = nn.Sequential(
        #     nn.Conv1d(param['dim_input_branch_features'], 512, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(512),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Conv1d(512, 512, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(512),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(512, 256, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(256, 256, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(256, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     # nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     # nn.BatchNorm1d(128),
        #     # nn.ReLU(),
        #     # nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     # nn.BatchNorm1d(128),
        #     # nn.ReLU(),
        #     nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        # )

        # self.trunk_net = nn.Sequential(
        #     nn.Conv1d(param['dim_input_trunk_features'], 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        # )

        # self.decoder_q = nn.Sequential(
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
        #                 kernel_size=5, stride=1, padding='same'),
        #     nn.ReLU(),
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
        #                 kernel_size=3, stride=1, padding='same')
        # )

        #     # Decoder: maps back to output size per timestep
        # self.decoder_w = nn.Sequential(
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
        #                 kernel_size=5, stride=1, padding='same'),
        #     nn.ReLU(),
        #     nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
        #                 kernel_size=3, stride=1, padding='same')
        # )
    

class DeepONet_convo(nn.Module):
    def __init__(self, param):
        super().__init__()

        self.branch_Conv = nn.Sequential(
            nn.Conv1d(param['dim_input_branch_features'], 512, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(512, 512, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(512, 256, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(256, 256, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(256, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        )

        self.trunk_net = nn.Sequential(
            nn.Conv1d(param['dim_input_trunk_features'], 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding='same', dilation=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, param["hidden_size"], kernel_size=5, stride=1, padding='same', dilation=5),
        )


        # Decoder: maps back to output size per timestep
        self.decoder_q = nn.Sequential(
            nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
                      kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
                      kernel_size=3, stride=1, padding='same')
        )

        # Decoder: maps back to output size per timestep
        self.decoder_w = nn.Sequential(
            nn.Conv1d(in_channels=param["hidden_size"], out_channels=param["hidden_size"],
                      kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.Conv1d(in_channels=param["hidden_size"], out_channels=3,
                      kernel_size=3, stride=1, padding='same')
        )

    def forward(self, branch_input, trunk_input, lengths_branch=None):
        # branch_input: (B, seq, dim_input_features)
        branch_feat = self.branch_Conv(branch_input.permute(0, 2, 1))  # (B, 64, seq)
        branch_feat = branch_feat.permute(0, 2, 1)  # (B, seq, 64)

        # trunk_input: (B, seq, dim_trunk_features)
        trunk_feat = self.trunk_net(trunk_input.permute(0, 2, 1))    # (B, seq, hidden)
        trunk_feat = trunk_feat.permute(0, 2, 1)    # (B, seq, hidden)

        combined = torch.einsum('btf,btf->btf',
                        branch_feat,
                        trunk_feat) # Einstein summation

        output_q = self.decoder_q(combined.permute(0, 2, 1))  # (B, out_size, seq)
        output_w = self.decoder_w(combined.permute(0, 2, 1))  # (B, out_size, seq)
        output = torch.cat((output_q, output_w), dim=1)

        return output.permute(0, 2, 1)  # (B, seq, out_size)
    

    
class TestModel(pl.LightningModule):
    def __init__(self, network, param):
        super().__init__()
        self.network = network
        self.param = param

    def forward(self, input_branch_data, input_trunk_data):
        output = self.network(input_branch_data, input_trunk_data)

        return output
    
    def training_step(self, batch):
        input_branch_data, input_trunk_data, output_labeled, mask = batch

        output_rnn = self.network(input_branch_data, input_trunk_data)

        output_rnn_m = output_rnn * mask[:,:,None]

        # loss = F.mse_loss(output_rnn_m, output_labeled, reduction='sum') / (mask.sum()*6)

        loss_mrp = F.mse_loss(output_rnn_m[:,:,:3], output_labeled[:,:,:3], reduction='sum') / (mask.sum()*3)
        loss_omega = F.mse_loss(output_rnn_m[:,:,3:], output_labeled[:,:,3:], reduction='sum') / (mask.sum()*3)

        loss = self.param["beta_mrp"] * loss_mrp + self.param["beta_omega"] * loss_omega

        self.log("train/train_loss_mrp", loss_mrp, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/train_loss_omega", loss_omega, prog_bar=True, on_step=False, on_epoch=True)
        # self.log("train/train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        return loss
    
    def validation_step(self, batch):
        input_branch_data, input_trunk_data, output_labeled, mask = batch

        output_rnn = self.network(input_branch_data, input_trunk_data)

        output_rnn_m = output_rnn * mask[:,:,None]

        # loss = F.mse_loss(output_rnn_m, output_labeled, reduction='sum') / (mask.sum()*6)

        loss_mrp = F.mse_loss(output_rnn_m[:,:,:3], output_labeled[:,:,:3], reduction='sum') / (mask.sum()*3)
        loss_omega = F.mse_loss(output_rnn_m[:,:,3:], output_labeled[:,:,3:], reduction='sum') / (mask.sum()*3)

        loss = loss_mrp + loss_omega

        self.log("valid/valid_loss_mrp", loss_mrp, prog_bar=True, on_step=False, on_epoch=True)
        self.log("valid/valid_loss_omega", loss_omega, prog_bar=True, on_step=False, on_epoch=True)
        self.log("valid/valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        return loss
    
    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr= self.param["initial_learning_rate"])

        scheduler = {
            'scheduler': ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-8),
            'monitor': 'train/train_loss_mrp',  # metric name to monitor (must match your log name!)
            'interval': 'epoch',           # 'step' or 'epoch'
            'frequency': 1,                # check every epoch
        }

        return {'optimizer': optimizer, 'lr_scheduler': scheduler}

        # return optimizer
    

# class TestModel_SDoN(pl.LightningModule):
#     def __init__(self, network, param):
#         super().__init__()
#         self.network = network
#         self.param = param

#     def forward(self, input_branch_data, input_trunk_data, lengths_input):
#         output = self.network(input_branch_data, input_trunk_data, lengths_input)

#         return output
    
#     def training_step(self, batch):
#         input_branch_data, input_trunk_data, output_labeled, mask = batch

#         lengths_input = mask.sum(dim=1)
#         output_rnn = self.network(input_branch_data, input_trunk_data, lengths_input)

#         output_rnn_m = output_rnn * mask[:,:,None]

#         loss_mrp = F.mse_loss(output_rnn_m[:,:,:3], output_labeled[:,:,:3], reduction='sum') / (mask.sum()*3)
#         loss_omega = F.mse_loss(output_rnn_m[:,:,3:], output_labeled[:,:,3:], reduction='sum') / (mask.sum()*3)

#         loss = self.param["beta_mrp"] * loss_mrp + self.param["beta_omega"] * loss_omega

#         self.log("train/train_loss_mrp", loss_mrp, prog_bar=True, on_step=False, on_epoch=True)
#         self.log("train/train_loss_omega", loss_omega, prog_bar=True, on_step=False, on_epoch=True)

#         return loss
    
#     def validation_step(self, batch):
#         input_branch_data, input_trunk_data, output_labeled, mask = batch

#         lengths_input = mask.sum(dim=1)
#         output_rnn = self.network(input_branch_data, input_trunk_data, lengths_input)

#         output_rnn_m = output_rnn * mask[:,:,None]

#         loss_mrp = F.mse_loss(output_rnn_m[:,:,:3], output_labeled[:,:,:3], reduction='sum') / (mask.sum()*3)
#         loss_omega = F.mse_loss(output_rnn_m[:,:,3:], output_labeled[:,:,3:], reduction='sum') / (mask.sum()*3)

#         loss = loss_mrp + loss_omega

#         self.log("valid/valid_loss_mrp", loss_mrp, prog_bar=True, on_step=False, on_epoch=True)
#         self.log("valid/valid_loss_omega", loss_omega, prog_bar=True, on_step=False, on_epoch=True)
#         self.log("valid/valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        
    
#     def configure_optimizers(self):
#         optimizer = Adam(self.parameters(), lr= self.param["initial_learning_rate"])

#         # scheduler = {
#         #     'scheduler': ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10),
#         #     'monitor': 'train/train_loss_omega',  # metric name to monitor (must match your log name!)
#         #     'interval': 'epoch',           # 'step' or 'epoch'
#         #     'frequency': 1,                # check every epoch
#         # }

#         # return {'optimizer': optimizer, 'lr_scheduler': scheduler}

#         return optimizer