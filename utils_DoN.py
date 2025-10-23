from torch.utils.data import Dataset
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.interpolate import make_interp_spline

class CustomDataset(Dataset):
    def __init__(self, input_branch, input_trunk, desired_output):
        self.input_branch = input_branch
        self.input_trunk = input_trunk
        self.desired_output = desired_output

    def __len__(self):
        return len(self.input_branch) # Used by the Dataloader to know how many batches to define

    def __getitem__(self, idx):
        return self.input_branch[idx], self.input_trunk[idx], self.desired_output[idx]
    
class CustomDataset_masked(Dataset):
    def __init__(self, input_branch, input_trunk, desired_output, mask):
        self.input_branch = input_branch
        self.input_trunk = input_trunk
        self.desired_output = desired_output
        self.mask = mask

    def __len__(self):
        return len(self.input_branch) # Used by the Dataloader to know how many batches to define

    def __getitem__(self, idx):
        return self.input_branch[idx], self.input_trunk[idx], self.desired_output[idx], self.mask[idx]


def skew_symmetric(p):
    """Return the skew-symmetric matrix of a 3D vector p"""
    return np.array([
        [0, -p[2], p[1]],
        [p[2], 0, -p[0]],
        [-p[1], p[0], 0]
    ])

def mrp_to_rotationMatrix(p):
    """
    Compute the 3x3 rotation matrix from a Modified Rodrigues Parameter (MRP) vector p.
    :param p: numpy array of shape (3,), the MRP vector
    :return: 3x3 numpy array, the rotation matrix R
    """
    # p = np.asarray(p, dtype=float)
    p_norm_sq = np.linalg.norm(p)**2
    I = np.eye(3)
    px = skew_symmetric(p)
    factor1 = 4 * (1 - p_norm_sq) / (1 + p_norm_sq)**2
    factor2 = 8 / (1 + p_norm_sq)**2

    R_mrp = I - factor1 * px + factor2 * (px @ px)

    return R_mrp

def err_mrp(p, p_est):
    R = mrp_to_rotationMatrix(p)
    R_est = mrp_to_rotationMatrix(p_est)
    cos_angle = (np.trace(R.T @ R_est) - 1) / 2
    cos_angle_clipped = np.clip(cos_angle, -1.0, 1.0)
    delta_angles = np.arccos(cos_angle_clipped)

    return delta_angles


def skew_symmetric_torch(p):
    # p: [B, T, 3]
    p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2]  # shape: [B, T]
    
    zeros = torch.zeros_like(p1)
    
    skew = torch.stack([
        torch.stack([zeros, -p3,  p2], dim=-1),
        torch.stack([ p3, zeros, -p1], dim=-1),
        torch.stack([-p2,  p1, zeros], dim=-1)
    ], dim=-2) 

    return skew  # [B, T, 3, 3]


def mrp2deriv(p, om):
    # p: [B, T, 3]
    B, T, _ = p.shape
    norm_sq = torch.sum(p ** 2, dim=-1, keepdim=True)  # [B, T, 1]

    I = torch.eye(3, device=p.device).expand(B, T, 3, 3)  # [B, T, 3, 3]

    skew = skew_symmetric_torch(p)                             # [B, T, 3, 3]

    p_vec = p.unsqueeze(-1)                              # [B, T, 3, 1]
    outer = p_vec @ p_vec.transpose(-1, -2)              # [B, T, 3, 3]

    Bmat = (1 - norm_sq).unsqueeze(-1) * I + 2 * skew + 2 * outer

    return  ((1/4) * Bmat @ om.unsqueeze(-1)).squeeze(-1)  # [B, T, 3, 1]


def spline_interpolate_angular_velocity(t_omega, omega, t_new, k=3):
    """
    Interpolate angular velocity vectors using B-spline interpolation.

    Parameters:
    - t_omega: original time vector (shape: [N])
    - omega: angular velocity values (shape: [N, 3] or [N])
    - t_new: new time vector to interpolate onto (shape: [M])
    - k: spline degree (default 3 for cubic)

    Returns:
    - omega_interp: interpolated angular velocity (shape: [M, 3])
    """
    t_omega = np.asarray(t_omega)
    omega = np.asarray(omega)

    # Compute overlap bounds among time arrays
    t_min = max(t_omega[0], t_new[0])
    t_max = min(t_omega[-1], t_new[-1])

    # Apply mask using NumPy
    time_lightcurves = t_new[(t_new >= t_min) & (t_new <= t_max)]

    omega_interp = np.empty((len(time_lightcurves), omega.shape[1]))

    for i in range(omega.shape[1]):
        spline = make_interp_spline(t_omega, omega[:, i], k=k)
        omega_interp[:, i] = spline(time_lightcurves)

    return omega_interp



# def pad_mag_epoch_output(MAG, EPOCH, JD, MRP, OMEGA, device, padding_value=0.0):
#     torch.random.seed(0)
#     """
#     Converts and pads MAG, EPOCH, OUTPUT lists to tensors of equal length.

#     Inputs:
#         MAG:    list of lists or arrays, each of shape (Ti,)
#         EPOCH:  list of lists or arrays, each of shape (Ti,)
#         OUTPUT: list of lists or arrays, each of shape (Ti, 7)

#     Returns:
#         padded_MAG:    (N, T_max)
#         padded_EPOCH:  (N, T_max)
#         padded_OUTPUT: (N, T_max1, 7)
#         mask:          (N, T_max)
#     """
#     # Get original lengths
#     length_input = [m.shape[0] for m in MAG]
#     T_max_input = max(length_input)
#     N = len(MAG)
    
#     # Pad sequences
#     padded_MAG = pad_sequence(MAG, batch_first=True, padding_value=padding_value)       # (N, T_max)
#     padded_EPOCHS = pad_sequence(EPOCH, batch_first=True, padding_value=padding_value)   # (N, T_max)
#     padded_JD = pad_sequence(JD, batch_first=True, padding_value=padding_value)   # (N, T_max)
#     padded_MRP = pad_sequence(MRP, batch_first=True, padding_value=padding_value)
#     padded_OMEGA = pad_sequence(OMEGA, batch_first=True, padding_value=padding_value)
 

    # # Build mask input
    # mask_input = torch.full((N, T_max_input), False, dtype=torch.bool).to(device)
    # for i, l in enumerate(length_input):
    #     mask_input[i, :l] = True

    # return padded_MAG, padded_EPOCHS, padded_JD, padded_MRP, padded_OMEGA, length_input, mask_input


# def pad_mag_epoch_output_repeat(MAG, EPOCH, JD, MRP, OMEGA, device):
#     torch.random.seed(0)
#     """
#     Pads MAG, EPOCH, OUTPUT lists with the last value of each sequence.

#     Inputs:
#         MAG:    list of (Ti,) tensors
#         EPOCH:  list of (Ti,) tensors
#         OUTPUT: list of (Ti, 7) tensors
#         epoch_trunk: list of (Ti,) tensors
#         OBS:    list of (Ti,) tensors

#     Returns:
#         padded_MAG:    (N, T_max)
#         padded_EPOCH:  (N, T_max)
#         padded_OUTPUT: (N, T_max, 7)
#         mask_input:    (N, T_max)
#         mask_output:   (N, T_max, 7)
#     """
#     # Get original lengths
#     length_input = [m.shape[0] for m in MAG]
#     T_max_input = max(length_input)
#     N = len(MAG)

#     def repeat_pad(seq_list, target_len):
#         padded = []
#         for s in seq_list:
#             pad_len = target_len - s.shape[0]
#             if pad_len > 0:
#                 last_val = s[-1:]
#                 pad = last_val.repeat(pad_len, *([1] * (s.dim() - 1)))
#                 s_padded = torch.cat([s, pad], dim=0)
#             else:
#                 s_padded = s
#             padded.append(s_padded)
#         return torch.stack(padded)

#     # Pad inputs
#     padded_MAG = repeat_pad(MAG, T_max_input).to(device)
#     padded_EPOCH = repeat_pad(EPOCH, T_max_input).to(device)
#     padded_JD = repeat_pad(JD, T_max_input).to(device)
#     padded_MRP = repeat_pad(MRP, T_max_input).to(device)
#     padded_OMEGA = repeat_pad(OMEGA, T_max_input).to(device)

#     # Build masks
#     mask_input = torch.full((N, T_max_input), False, dtype=torch.bool).to(device)
#     for i, l in enumerate(length_input):
#         mask_input[i, :l] = True

#     return padded_MAG, padded_EPOCH, padded_JD, padded_MRP, padded_OMEGA, length_input, mask_input


def create_padding(light_curves, min_length=46, max_length=96, padding_strategy='zero'):
    np.random.seed(0)

    """
    Randomly truncate light curves and pad them back to maximum length.
    Parameters:
    -----------
    light_curves : array-like
        List or array of light curves, each with the same length
    min_length : int, default=46
        Minimum length after truncation
    max_length : int, default=96
        Maximum length (original length and final padded length)
    padding_strategy : str
        'zero' - pad with zeros (default)
        'last' - pad with last value of truncated curve
    
    Returns:
    --------
    processed_curves : list
        List of truncated and padded light curves
    truncation_lengths : list
        List of the truncation lengths used for each curve
    masks : list
        List of binary masks (1 for real data, 0 for padding)
    """
    
    processed_curves = []
    truncation_lengths = []
    masks = []
    
    for curve in light_curves:
        truncation_length = np.random.randint(min_length, max_length + 1)
        truncated_curve = np.array(curve[:truncation_length])
        
        # Create mask: 1 for real data, 0 for padding
        mask = np.ones(max_length)
        
        if len(truncated_curve) < max_length:
            padding_needed = max_length - len(truncated_curve)
            
            # Determine padding value based on strategy
            if padding_strategy == 'zero':
                pad_value = 0
            elif padding_strategy == 'last':
                pad_value = truncated_curve[-1]
            
            # Apply padding
            padded_curve = np.pad(truncated_curve, (0, padding_needed), 
                                mode='constant', constant_values=pad_value)
            
            # Update mask: set padding positions to 0
            mask[truncation_length:] = 0
        else:
            padded_curve = truncated_curve
            # mask remains all 1s
        
        processed_curves.append(padded_curve)
        truncation_lengths.append(truncation_length)
        masks.append(mask)
    
    return processed_curves, truncation_lengths, masks

def apply_mask_to_multicomponent(data, mask):
    """
    Apply 1D mask to multi-component data by broadcasting.
    
    Parameters:
    -----------
    data : array-like
        Data array, can be 1D or 2D
    mask : array-like
        1D mask array
    
    Returns:
    --------
    masked_data : np.ndarray
        Data with mask applied
    """
    data = np.array(data)
    mask = np.array(mask)
    
    if data.ndim == 1:
        # 1D data: direct multiplication
        return data * mask
    elif data.ndim == 2:
        # 2D data: broadcast mask across all components
        return data * mask[:, np.newaxis]
    else:
        raise ValueError(f"Data must be 1D or 2D, got {data.ndim}D")


def plot_results(time, true_values, predicted_values, flag):

    plt.rcParams.update({'font.size': 28})

    if flag == 'mrp':

        plt.figure(figsize=(12, 9))
        plt.plot(time, true_values[:, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$p_1$')
        plt.plot(time, predicted_values[:, 0], label='$\hat{p}_1$', linestyle='-')
        plt.plot(time, true_values[:, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$p_2$')
        plt.plot(time, predicted_values[:, 1], label='$\hat{p}_2$', linestyle='-')
        plt.plot(time, true_values[:, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$p_3$')
        plt.plot(time, predicted_values[:, 2], label='$\hat{p}_3$', linestyle='-')
        plt.xlabel('Time (s)')
        plt.ylabel('$p$')
        plt.legend(loc='best', ncol=3) # Best location on 3 columns
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        plt.show()


    elif flag == 'omega':

        plt.figure(figsize=(12, 9))
        plt.plot(time, true_values[:, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$\omega_1$')
        plt.plot(time, predicted_values[:, 0], label='$\hat{\omega}_1$', linestyle='-')
        plt.plot(time, true_values[:, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$\omega_2$')
        plt.plot(time, predicted_values[:, 1], label='$\hat{\omega}_2$', linestyle='-')
        plt.plot(time, true_values[:, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$\omega_3$')
        plt.plot(time, predicted_values[:, 2], label='$\hat{\omega}_3$', linestyle='-')
        plt.xlabel('Time (s)')
        plt.ylabel('$\omega$ (deg/s)')
        plt.legend(loc='best', ncol=3) # Place location in best spot
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        plt.show()


def plot_results_extrapolation(time, true_values, predicted_values, length, flag):

    plt.rcParams.update({'font.size': 28})

    if flag == 'mrp':

        plt.figure(figsize=(12, 9))
        # plt.subplot(3,1,2)
        plt.plot(time[:length], true_values[:length, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$p_1$')
        plt.plot(time[:length], predicted_values[:length, 0], label='$\hat{p}_1$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$p_2$')
        plt.plot(time[:length], predicted_values[:length, 1], label='$\hat{p}_2$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$p_3$')
        plt.plot(time[:length], predicted_values[:length, 2], label='$\hat{p}_3$', linestyle='-')

        plt.plot(time[length:], true_values[length:, 0], color='C0', marker='o', markersize=5, markerfacecolor='none',  markeredgecolor='C0', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 0], color='C0', linestyle='-')
        plt.plot(time[length:], true_values[length:, 1], color='C1', marker='o', markersize=5, markerfacecolor='none',  markeredgecolor='C1', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 1], color='C1', linestyle='-')
        plt.plot(time[length:], true_values[length:, 2], color='C2', marker='o', markersize=5, markerfacecolor='none',  markeredgecolor='C2', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 2], color='C2', linestyle='-')

        plt.axvline(x=time[length], color='r', linestyle='-', linewidth=1.5, label='Start Extrapolation')

        # Now create legend with ncol=3 → this will put 6 items in 2 rows, then the 7th on row 3
        # Get all handles and labels
        handles, labels = plt.gca().get_legend_handles_labels()

        # First legend: first 6 items, 3 columns
        legend1 = plt.legend(
            handles[:6],
            labels[:6],
            loc='upper left',
            ncol=3,
            fontsize=26,
            frameon=True,
            fancybox=False,
            shadow=False,
            columnspacing=1.2,
            handletextpad=0.4,
            handlelength=1.5,
            bbox_to_anchor=(0, 1),  # Anchor at top-left of axes
            bbox_transform=plt.gca().transAxes
        )

        # Second legend: last item only, centered below first legend
        plt.legend(
            [handles[6]],
            [labels[6]],
            loc='upper left',
            fontsize=26,
            frameon=True,
            fancybox=False,
            shadow=False,
            # handlelength=1.5,
            bbox_to_anchor=(0, 0.82),  # Just below the first legend
            bbox_transform=plt.gca().transAxes
        )

        # Add the second legend back to the plot (it was removed by the second call)
        plt.gca().add_artist(legend1)

        plt.xlabel('Time (s)')
        plt.ylabel('$p$')
        # plt.legend(loc='best', ncol=4) # Best location on 3 columns
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        # plt.savefig('mrp_median.eps', dpi=300, bbox_inches='tight')
        plt.show()


    elif flag == 'omega':

        plt.figure(figsize=(12, 9))
        # plt.subplot(3,1,3)
        plt.plot(time[:length], true_values[:length, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$\omega_1$')
        plt.plot(time[:length], predicted_values[:length, 0], label='$\hat{\omega}_1$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$\omega_2$')
        plt.plot(time[:length], predicted_values[:length, 1], label='$\hat{\omega}_2$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$\omega_3$')
        plt.plot(time[:length], predicted_values[:length, 2], label='$\hat{\omega}_3$', linestyle='-')

        plt.plot(time[length:], true_values[length:, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 0], color='C0', linestyle='-')
        plt.plot(time[length:], true_values[length:, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 1], color='C1', linestyle='-')
        plt.plot(time[length:], true_values[length:, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--')
        plt.plot(time[length:], predicted_values[length:, 2], color='C2', linestyle='-')

        plt.axvline(x=time[length], color='r', linestyle='-', linewidth=1.5, label='Start Extrapolation')

        handles, labels = plt.gca().get_legend_handles_labels()

        # First legend: first 6 items, 3 columns
        legend1 = plt.legend(
            handles[:6],
            labels[:6],
            loc='upper left',
            ncol=3,
            fontsize=26,
            frameon=True,
            fancybox=False,
            shadow=False,
            columnspacing=1.2,
            handletextpad=0.4,
            handlelength=1.5,
            bbox_to_anchor=(0, 1),  # Anchor at top-left of axes
            bbox_transform=plt.gca().transAxes
        )

        # Second legend: last item only, centered below first legend
        plt.legend(
            [handles[6]],
            [labels[6]],
            loc='upper left',
            fontsize=26,
            frameon=True,
            fancybox=False,
            shadow=False,
            # handlelength=1.5,
            bbox_to_anchor=(0, 0.82),  # Just below the first legend
            bbox_transform=plt.gca().transAxes
        )

        # Add the second legend back to the plot (it was removed by the second call)
        plt.gca().add_artist(legend1)

        plt.xlabel('Time (s)')
        plt.ylabel('$\omega$ (deg/s)')
        # plt.legend(loc='best', ncol=4) # Place location in best spot
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        # plt.savefig('omega_median.eps', dpi=300, bbox_inches='tight')
        plt.show()


def plot_results_interp(time, true_values, predicted_values, length, flag):

    plt.rcParams.update({'font.size': 16})

    if flag == 'mrp':

        plt.figure(figsize=(10, 7))
        plt.plot(time[:length], true_values[:length, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$p_1$')
        plt.plot(time[:length], predicted_values[:length, 0], label='$\hat{p}_1$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$p_2$')
        plt.plot(time[:length], predicted_values[:length, 1], label='$\hat{p}_2$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$p_3$')
        plt.plot(time[:length], predicted_values[:length, 2], label='$\hat{p}_3$', linestyle='-')

        plt.xlabel('Time (s)')
        plt.ylabel('$p$ (deg)')
        plt.legend(loc='best', ncol=3) # Best location on 3 columns
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        plt.show()


    elif flag == 'omega':

        plt.figure(figsize=(10, 7))
        plt.plot(time[:length], true_values[:length, 0], color='C0', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C0', linestyle='--', label='$\omega_1$')
        plt.plot(time[:length], predicted_values[:length, 0], label='$\hat{\omega}_1$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 1], color='C1', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C1', linestyle='--', label='$\omega_2$')
        plt.plot(time[:length], predicted_values[:length, 1], label='$\hat{\omega}_2$', linestyle='-')
        plt.plot(time[:length], true_values[:length, 2], color='C2', marker='o', markersize=5, markerfacecolor='none', markeredgecolor='C2', linestyle='--', label='$\omega_3$')
        plt.plot(time[:length], predicted_values[:length, 2], label='$\hat{\omega}_3$', linestyle='-')

        plt.xlabel('Time (s)')
        plt.ylabel('$\omega$ (deg/s)')
        plt.legend(loc='best', ncol=3) # Place location in best spot
        plt.grid()
        plt.ylim([-1, 1])
        plt.tight_layout()
        plt.show()
        