import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pytorch_lightning as pl
import torch

class Simple_rnn(nn.Module):
    def __init__(self, param):
        super().__init__()

        self.rnn_layer = nn.LSTM(input_size=param["dim_input_features"], hidden_size=param["hidden_size"], num_layers=param["num_layers_rnn"], batch_first=True, bidirectional=True)

        self.denseLayer = nn.Sequential(
            nn.Linear(in_features=2*param["hidden_size"], out_features=param["output_size"])
        )

    def forward(self, input_data, lengths_input):
        input_data_pack = pack_padded_sequence(input_data, lengths=lengths_input.cpu(), batch_first=True, enforce_sorted=False)
        output_rnn, _ = self.rnn_layer(input_data_pack)
        output_rnn, _ = pad_packed_sequence(output_rnn, batch_first=True, total_length=input_data.shape[1])
        output = self.denseLayer(output_rnn)

        return output
    
class TestModel(pl.LightningModule):
    def __init__(self, network, param):
        super().__init__()
        self.network = network
        self.param = param

    def forward(self, input_data, lengths_input):
        output = self.network(input_data, lengths_input)

        return output
    
    def training_step(self, batch):
        input_data, output_labeled, mask = batch

        # Build mask input
        lengths_input = mask.sum(dim=1)

        output_rnn = self.network(input_data, lengths_input)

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
        input_data, output_labeled, mask = batch

        # Build mask input
        lengths_input = mask.sum(dim=1)

        output_rnn = self.network(input_data, lengths_input)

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
