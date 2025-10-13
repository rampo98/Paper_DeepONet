import os
import numpy as np
import matplotlib.pyplot as plt
from spiceypy import furnsh, kclear, str2et, et2utc
import torch
from torch.utils.data import random_split, DataLoader
import json
from datetime import datetime, timedelta
from utils_DoN import *
from architecture_DoN import *

import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
 
# Setup
np.random.seed(0)
torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set font
plt.rcParams.update({'font.size': 16})

# Load kernel spice
desktop_path = os.path.dirname(os.getcwd())
kclear()
furnsh(os.path.join(desktop_path, 'LightCurves', 'data', 'latest_leapseconds.tls'))

# Load JSON file
with open('dataset_simulated_10000.json', 'r') as f:
    data = json.load(f) # One dictionary for light curve

model_path = "models/model_path_DoN.pth"
param_path = "models/model_params_DoN.pth"

flag_train_model = False  # True to train the model, False to load the model
years = []
day_of_year = []
hour_of_day = []
mag = []
mrp = []
omega = []
length = []
utc_times = []
jd_times = []

n_points = len(data[0])
duration = 5*60
time_grid = np.linspace(0, duration, n_points)

for cell_dict in data:
    year_i = [item['year'] for item in cell_dict]
    day_i = [item['day_of_year'] for item in cell_dict]
    hour_i = [item['hour_of_day'] for item in cell_dict]
    mag_i = [item['mag'] for item in cell_dict]
    mrp_i = [item['mrp'] for item in cell_dict]
    om_i = [item['omega'] for item in cell_dict]

    years.append(year_i)
    day_of_year.append(day_i)
    hour_of_day.append(hour_i)
    mag.append(mag_i)
    mrp.append(mrp_i)
    omega.append(om_i)
    length.append(time_grid)

    # Convert each year_i, day_i, hour_i triple to UTC string
    utc_str_list = []
    jd_str_list = []
    for y, d, h in zip(year_i, day_i, hour_i):
        dt = datetime(y, 1, 1) + timedelta(days=d - 1, hours=h)
        utc_str = dt.strftime('%Y-%m-%dT%H:%M:%S')
        utc_str_list.append(utc_str)
        et = str2et(utc_str)
        jd_str_list.append(float(et2utc(et, 'J', 6).replace('JD', '').strip()))

    utc_times.append(utc_str_list)
    jd_times.append(jd_str_list)
    
# BUILDING DATASET FOR TRAINING
mean_jd = np.mean(jd_times)
std_jd = np.std(jd_times)
jd_times_scaled = [[(jd - mean_jd) / std_jd for jd in jd_times_curve] for jd_times_curve in jd_times]

mean_t = np.mean(length)
std_t = np.std(length)
t_scaled = [[(t - mean_t) / std_t for t in length_curve] for length_curve in length]

mean_mag = np.mean(mag)
std_mag = np.std(mag)
mag = [[(m - mean_mag) / std_mag for m in mag_curve] for mag_curve in mag]

all_angvel = np.concatenate(omega, axis=0)  # shape (N, d)
mean_om = all_angvel.mean(axis=0)
std_om = all_angvel.std(axis=0)
omega = [(angvel - mean_om) / std_om for angvel in omega]

all_mrp = np.concatenate(mrp, axis=0)  # shape (N, d)
mean_mrp = all_mrp.mean(axis=0)
std_mrp = all_mrp.std(axis=0)
mrp = [(mrp_vec - mean_mrp) / std_mrp for mrp_vec in mrp]

# Truncate and create padding for inputs/outputs
mag_pad, lengths_input, mask = create_padding(mag, min_length=46, max_length=96, padding_strategy='zero')
length_pad = [l * m for l,m in zip(t_scaled, mask)]
jd_times_pad = [jd * m for jd,m in zip(jd_times_scaled, mask)]
mrp_pad = [apply_mask_to_multicomponent(m_i, m) for m_i,m in zip(mrp, mask)]
omega_pad = [apply_mask_to_multicomponent(om, m) for om,m in zip(omega, mask)]

# Keep values for later use
times_total = t_scaled
jd_times_total = jd_times_scaled
mrp_total = mrp
omega_total = omega
mag_total = mag

# Convert to tensors
mag = [torch.tensor(m, dtype=torch.float32).to(device) for m in mag_pad]
t_scaled = [torch.tensor(e, dtype=torch.float32).to(device) for e in length_pad]
jd_times_scaled = [torch.tensor(e, dtype=torch.float32).to(device) for e in jd_times_pad]

mrp = [torch.tensor(e, dtype=torch.float32).to(device) for e in mrp_pad]
omega_scaled = [torch.tensor(e, dtype=torch.float32).to(device) for e in omega_pad]

INPUT_branch_data = [torch.vstack([mag[i], t_scaled[i], jd_times_scaled[i]]).permute(1,0) for i in range(len(mag))] # 3 features

INPUT_trunk_data = [torch.vstack([t_scaled[i], jd_times_scaled[i]]).permute(1,0) for i in range(len(t_scaled))] # 2 features
OUTPUT_data = [torch.hstack([mrp[i], omega_scaled[i]]) for i in range(len(mrp))]

mask = [torch.tensor(m, dtype=torch.float32).to(device) for m in mask]
Dataset_tot = CustomDataset_masked(INPUT_branch_data, INPUT_trunk_data, OUTPUT_data, mask)

np.random.seed(0)
torch.manual_seed(0)
pl.seed_everything(0, workers=True)

test_size = 0.15
train_valid_size = int((1-test_size) * len(Dataset_tot))

test_size = len(Dataset_tot) - train_valid_size
train_dataset, test_dataset = random_split(Dataset_tot, [train_valid_size, test_size])


## TRAINING ##
epochs = 1000
batch_size = 128  # equivalent to 2^5 in MATLAB
initialLearnRate = 1e-3
finalLearnRate = 1e-3
learning_rate = initialLearnRate

# Save some parameters for later use
param = {
    "num_layers_rnn": 2,
    "input_len_seq": n_points,
    "output_length": n_points,
    "dim_input_branch_features": 3,
    "dim_input_trunk_features": 2,
    "hidden_size": 128,
    'dropout': 0.1,
    "output_size": 6, #6
    "initial_learning_rate": learning_rate,
    "final_learning_rate": finalLearnRate,
    "beta_mrp": 1.0,
    "beta_omega": 1.0,
}

if flag_train_model:
    print("Train new model...")
    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Instantiate Lightning model
    network = DeepONet_convo(param)
    TestNetwork = TestModel(network, param)

    # Create TensorBoard logger
    logger = TensorBoardLogger("lightning_logs")

    # tensorboard --logdir lightning_logs/

    lr_monitor = LearningRateMonitor(logging_interval='epoch')  # or 'step' for finer granularity

    checkpoint_callback = ModelCheckpoint(
        monitor="valid/valid_loss",       # or whatever metric you track
        mode="min",               # or "max" if higher is better
        save_top_k=1,             # only save the best
        filename="best-{epoch}-{val_loss:.4f}",  # optional naming
    )

    # early_stop_callback = EarlyStopping(
    #     monitor="valid/valid_loss",   # metric to monitor (can be accuracy, etc.)
    #     min_delta=1e-8,       # minimum change in the monitored quantity to qualify as an improvement
    #     patience=30,          # number of validation epochs with no improvement before stopping
    #     verbose=True,
    #     mode="min"            # "min" if val_loss, "max" if val_accuracy
    # )

    # Define Lightning Trainer
    trainer = pl.Trainer(
        callbacks=[checkpoint_callback, lr_monitor],
        max_epochs=epochs,
        log_every_n_steps=1,
        logger=logger,
        accelerator='auto'  # Use GPU if available
    )


    print('Start Training...')
    trainer.fit(model=TestNetwork, train_dataloaders=train_data_loader, val_dataloaders=valid_data_loader)

    best_model_path = checkpoint_callback.best_model_path
    TestNetwork_best = TestModel.load_from_checkpoint(best_model_path, param=param, network=network)

    pytorch_total_params = sum(p.numel() for p in TestNetwork_best.parameters())
    pytorch_total_params_trainable = sum(p.numel() for p in TestNetwork_best.parameters() if p.requires_grad)

    torch.save(TestNetwork_best.state_dict(), model_path)
    torch.save(param, param_path)

else:
    print('Load existing model...')
    param = torch.load(param_path)
    network = DeepONet_convo(param)
    TestNetwork_best = TestModel(network, param)
    TestNetwork_best.load_state_dict(torch.load(model_path))
    pytorch_total_params = sum(p.numel() for p in TestNetwork_best.parameters())
    pytorch_total_params_trainable = sum(p.numel() for p in TestNetwork_best.parameters() if p.requires_grad)

# Evaluate Test dataset
TestNetwork_best.to(device).eval()

n_test = len(test_dataset)
# jd_start_test = torch.tensor([jd_times[i][0] for i in test_dataset.indices], dtype=torch.float32)
times_test = [times_total[i] for i in test_dataset.indices]
jd_times_test = [jd_times_total[i] for i in test_dataset.indices]
mrp_test = [mrp_total[i] for i in test_dataset.indices]
omega_test = [omega_total[i] for i in test_dataset.indices]

mag_test_plot = [mag_total[i] for i in test_dataset.indices]

## BUILD DATASET FOR EXTRAPOLATION POINTS ##
new_times_scaled = [torch.tensor(e, dtype=torch.float32).to(device) for e in times_test]
jd_test_scaled = [torch.tensor(e, dtype=torch.float32).to(device) for e in jd_times_test]

## BUILD 2nd DATASET FOR INTERPOLATED POINTS ##
mrp_new = [torch.tensor(e, dtype=torch.float32).to(device) for e in mrp_test]
omega_scaled_new = [torch.tensor(e, dtype=torch.float32).to(device) for e in omega_test]

# Convert Subset to a list of its elements
test_dataset_new_interp = list(test_dataset)

for i in range(n_test):
    x, y, z, w = test_dataset[i]
    new_y = torch.vstack([new_times_scaled[i], jd_test_scaled[i]]).permute(1, 0)
    new_z = torch.hstack([mrp_new[i], omega_scaled_new[i]])
    test_dataset_new_interp[i] = (x, new_y, new_z, w)

test_data_loader = DataLoader(test_dataset_new_interp, batch_size=1, shuffle=False)

output_true = []
output_est = []
mask_test = []
lengths_tot = []
mag_test = []
time_vect_branch = []
time_vect_trunk = []
JD_start_lc = []
loss_value_interp = []

with torch.no_grad():
    for b in test_data_loader:
        x_input_b, x_input_t, y_label, mask_i = b
        lengths_input_i = mask_i.sum(dim=1)
        out_b = TestNetwork_best(x_input_b.to(device), x_input_t.to(device))
        out_b_masked = out_b #* mask_i[:,:,None]
        if lengths_input_i == n_points:
            loss_value_interp.append(np.nan)
        else:
            loss_mrp_i = F.mse_loss(out_b_masked[:,int(lengths_input_i):,:3], y_label[:,int(lengths_input_i):,:3], reduction='mean') #/ (mask_i.sum()*3)
            loss_omega_i = F.mse_loss(out_b_masked[:,int(lengths_input_i):,3:], y_label[:,int(lengths_input_i):,3:], reduction='mean') #/ (mask_i.sum()*3)
            loss_value_interp.append((loss_mrp_i+loss_omega_i).cpu().item())

        output_est.append(out_b.squeeze().cpu().numpy())
        output_true.append(y_label.squeeze().cpu().numpy())
        mask_test.append(mask_i.squeeze().cpu().numpy())
        lengths_tot.append(lengths_input_i.squeeze().cpu().numpy())
        mag_test.append(x_input_b[:,:,0].cpu().numpy())
        time_vect_branch.append(x_input_b[:,:,1].cpu().numpy())
        time_vect_trunk.append(x_input_t[:,:,0].cpu().numpy())
        JD_start_lc.append(x_input_b[0,0,2].cpu().item())

lengths_tot = np.array(lengths_tot)
mask_test = np.array(mask_test)
output_true = np.array(output_true)
output_true = output_true
output_est = np.array(output_est)
output_est = output_est
mag_test = np.array(mag_test).squeeze()
time_vect_branch = np.array(time_vect_branch).squeeze()
time_vect_trunk = np.array(time_vect_trunk).squeeze()
JD_start_lc = np.array(JD_start_lc).squeeze() * std_jd + mean_jd
loss_value_interp = np.array(loss_value_interp).squeeze()

# -----------------------------
# Unscale MRP and Omega outputs
# -----------------------------
output_true[:, :, :3] = output_true[:, :, :3] * std_mrp + mean_mrp
output_est[:, :, :3]  = output_est[:, :, :3] * std_mrp + mean_mrp

omega_true = output_true[:, :, 3:]  # shape: [B, T, 3]
omega_est  = output_est[:, :, 3:]

omega_true = omega_true * std_om + mean_om
omega_est  = omega_est * std_om + mean_om

# -----------------------------
# Geodesic distance (MRP) only on extrapolated points
# -----------------------------
ERR_mrp = []
for i in range(len(output_true)):
    start_idx = int(lengths_tot[i])   # start AFTER known length
    n_tail = n_points - start_idx
    if n_tail <= 0:
        ERR_mrp.append(np.array([]))
        continue

    vec_i = np.zeros(n_tail)
    for j in range(n_tail):
        idx = start_idx + j
        true_val = output_true[i, idx, :3]
        est_val  = output_est[i, idx, :3]
        vec_i[j] = err_mrp(true_val, est_val)
    ERR_mrp.append(np.degrees(vec_i))

average_geodesic_distance = [np.mean(err) if len(err) > 0 else np.nan for err in ERR_mrp]
std_average_geodesic_distance = [np.std(err) if len(err) > 0 else np.nan for err in ERR_mrp]

# -----------------------------
# Omega magnitude error (only extrapolated points)
# -----------------------------
om_mag_true = np.linalg.norm(omega_true, axis=-1)
om_mag_est  = np.linalg.norm(omega_est, axis=-1)
mag_om_error_abs_deg = np.degrees(np.abs(om_mag_est - om_mag_true))

average_err_mag_om = []
std_average_err_mag_om = []

for i in range(len(output_true)):
    start_idx = int(lengths_tot[i])
    tail = mag_om_error_abs_deg[i, start_idx:]
    if len(tail) == 0:
        average_err_mag_om.append(np.nan)
        std_average_err_mag_om.append(np.nan)
    else:
        average_err_mag_om.append(np.mean(tail))
        std_average_err_mag_om.append(np.std(tail))

# -----------------------------
# Omega direction error (only extrapolated points)
# -----------------------------
versor_om_true = omega_true / om_mag_true[..., np.newaxis]
versor_om_est  = omega_est  / om_mag_est[...,  np.newaxis]

average_err_dir_om = []
std_average_err_dir_om = []

for i in range(len(omega_true)):
    start_idx = int(lengths_tot[i])
    if start_idx >= omega_true.shape[1]:
        average_err_dir_om.append(np.nan)
        std_average_err_dir_om.append(np.nan)
        continue

    cos_angle = np.sum(versor_om_true[i, start_idx:] * versor_om_est[i, start_idx:], axis=-1)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    direction_error_deg = np.degrees(np.arccos(cos_angle))
    average_err_dir_om.append(np.mean(direction_error_deg))
    std_average_err_dir_om.append(np.std(direction_error_deg))

# -----------------------------
# Metrics summary
# -----------------------------
geodesic_distance_average_metric_for_comparison = np.nanmean(average_geodesic_distance)
err_mag_ang_vel_for_comparison = np.nanmean(average_err_mag_om)
err_dir_ang_vel_for_comparison = np.nanmean(average_err_dir_om)

print(f"Average Geodesic Distance (deg): {geodesic_distance_average_metric_for_comparison:.4f} "
      f"and std: {np.nanstd(average_geodesic_distance):.4f}")
print(f"Average Magnitude Error Omega (deg/s): {err_mag_ang_vel_for_comparison:.4f} "
      f"and std: {np.nanstd(average_err_mag_om):.4f}")
print(f"Average Direction Error Omega (deg): {err_dir_ang_vel_for_comparison:.4f} "
      f"and std: {np.nanstd(average_err_dir_om):.4f}")
print(f"Mean loss per light curve: {np.mean(loss_value_interp):.4f} and std: {np.std(loss_value_interp):.4f}")


# PLOT BEST SOLUTION
best_index = np.nanargmin(loss_value_interp)
print(f"Best LightCurve Index: {best_index}, Loss Value: {loss_value_interp[best_index]:.4f}, Geodesic Distance: {average_geodesic_distance[best_index]:.4f} deg, Mag_om: {average_err_mag_om[best_index]:.4f} deg/s, Dir_om: {average_err_dir_om[best_index]:.4f} deg") # Value of the metric
# Convert JD to UTC as Y-M-D-S for the start time of the best light curve
et_best = (JD_start_lc[best_index] - 2451545) * 86400  # Convert JD to ET
utc_best = et2utc(et_best, 'ISOC', 0) 

# Plot light curve
# plt.figure(figsize=(10, 7)) 
# plt.plot(time_vect_branch[best_index][:int(lengths_tot[best_index])]*std_t+mean_t, mag_test[best_index][:int(lengths_tot[best_index])]*std_mag+mean_mag, 'k') # label='True Light Curve')
# plt.xlabel(f'Time (s) + {utc_best} UTC')
# plt.ylabel('Magnitude')
# # plt.legend()
# plt.grid()
# ax = plt.gca()  # Get Current Axes
# ax.invert_yaxis()  # Invert y-axis for astronomical magnitude
# # plt.title('Light Curve Comparison (Best Case)')
# plt.show()

# MRPs components over time for best case
time_axis_best = time_vect_trunk[best_index]*std_t+mean_t
mrp_components = output_true[best_index][:, :3]
mrp_components_est = output_est[best_index][:, :3]
# plot_results_extrapolation(time_axis_best, mrp_components, mrp_components_est, int(lengths_tot[best_index]), 'mrp')

err_att_best = np.linalg.norm(mrp_components - mrp_components_est, axis=1)

# Angular velocity components over time for best case
ang_vel_components = np.degrees(omega_true[best_index])
ang_vel_components_est = np.degrees(omega_est[best_index])
# plot_results_extrapolation(time_axis_best, ang_vel_components, ang_vel_components_est, int(lengths_tot[best_index]), 'omega')

err_om_best = np.linalg.norm(ang_vel_components - ang_vel_components_est, axis=1)

# PLOT WORST SOLUTION
worst_index = np.nanargmax(loss_value_interp)
print(f"Worst LightCurve Index: {worst_index}, Loss Value: {loss_value_interp[worst_index]:.4f}, Geodesic Distance: {average_geodesic_distance[worst_index]:.4f} deg, Mag_om: {average_err_mag_om[worst_index]:.4f} deg/s, Dir_om: {average_err_dir_om[worst_index]:.4f} deg")
et_worst = (JD_start_lc[worst_index] - 2451545) * 86400  # Convert JD to ET
utc_worst = et2utc(et_worst, 'ISOC', 0)

# # Plot light curve
# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_branch[worst_index][:int(lengths_tot[worst_index])]*std_t+mean_t, mag_test[worst_index][:int(lengths_tot[worst_index])]*std_mag+mean_mag, 'k') # label='True Light Curve')
# plt.xlabel(f'Time (s) + {utc_worst} UTC')
# plt.ylabel('Magnitude')
# # plt.legend()
# plt.grid()
# ax = plt.gca()  # Get Current Axes
# ax.invert_yaxis()  
# # plt.title('Light Curve Comparison (Worst Case)')
# plt.show()

# MRP components over time for worst case
time_axis_worst = time_vect_trunk[worst_index]*std_t+mean_t
mrp_components = output_true[worst_index][:, :3]
mrp_components_est = output_est[worst_index][:, :3]
# plot_results_extrapolation(time_axis_worst, mrp_components, mrp_components_est, int(lengths_tot[worst_index]), 'mrp')

err_att_worst = np.linalg.norm(mrp_components - mrp_components_est, axis=1)

# Angular velocity components over time for worst case
ang_vel_components = np.degrees(omega_true[worst_index])
ang_vel_components_est = np.degrees(omega_est[worst_index])
# plot_results_extrapolation(time_axis_worst, ang_vel_components, ang_vel_components_est, int(lengths_tot[worst_index]), 'omega')

err_om_worst = np.linalg.norm(ang_vel_components - ang_vel_components_est, axis=1)

# Get lightcurve associated to median solution
# Get index of the lightcurve whose geodesic distance is closest to the median of the average_geodesic_distance array
median_index = int(np.nanargmin(np.abs(loss_value_interp - np.nanmedian(loss_value_interp))))
print(f"Median LightCurve Index: {median_index}, Loss Value: {loss_value_interp[median_index]:.4f}, Geodesic Distance: {average_geodesic_distance[median_index]:.4f} deg, Mag_om: {average_err_mag_om[median_index]:.4f} deg/s, Dir_om: {average_err_dir_om[median_index]:.4f} deg")
et_median = (JD_start_lc[median_index] - 2451545) * 86400  # Convert JD to ET
utc_median = et2utc(et_median, 'ISOC', 0)

# Subplot light curve
# plt.figure(figsize=(12, 7))
# plt.subplot(3,1,1)
plt.figure(figsize=(10, 7))
plt.plot(time_vect_trunk[median_index][:int(lengths_tot[median_index])]*std_t+mean_t, mag_test[median_index][:int(lengths_tot[median_index])]*std_mag+mean_mag, 'k') # label='True Light Curve')
plt.plot(time_vect_trunk[median_index][int(lengths_tot[median_index]):]*std_t+mean_t, np.array(mag_test_plot[median_index][int(lengths_tot[median_index]):])*std_mag+mean_mag, 'k')
plt.axvline(x=time_vect_trunk[median_index][int(lengths_tot[median_index])]*std_t+mean_t, color='r', linestyle='-', linewidth=1.5, label='Start Extrapolation')
plt.xlabel(f'Time (s) + {utc_median} UTC')
plt.ylabel('Magnitude')
plt.legend()
plt.grid()
ax = plt.gca()  # Get Current Axes
ax.invert_yaxis() 
# plt.title('Light Curve Comparison (Median Case)')
plt.show()  

# Plot light curve
# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_branch[median_index][:int(lengths_tot[median_index])]*std_t+mean_t, mag_test[median_index][:int(lengths_tot[median_index])]*std_mag+mean_mag, 'k') # label='True Light Curve')
# plt.xlabel(f'Time (s) + {utc_median} UTC')
# plt.ylabel('Magnitude')
# # plt.legend()
# plt.grid()
# ax = plt.gca()  # Get Current Axes
# ax.invert_yaxis() 
# # plt.title('Light Curve Comparison (Median Case)')
# plt.show()  

# MRP components over time for median case
time_axis_median = time_vect_trunk[median_index]*std_t+mean_t
mrp_components = output_true[median_index][:, :3]
mrp_components_est = output_est[median_index][:, :3]
plot_results_extrapolation(time_axis_median, mrp_components, mrp_components_est, int(lengths_tot[median_index]), 'mrp')

err_att_median = np.linalg.norm(mrp_components - mrp_components_est, axis=1)

# Angular velocity components over time for median case
ang_vel_components = np.degrees(omega_true[median_index])
ang_vel_components_est = np.degrees(omega_est[median_index])
plot_results_extrapolation(time_axis_median, ang_vel_components, ang_vel_components_est, int(lengths_tot[median_index]), 'omega')

err_om_median = np.linalg.norm(ang_vel_components - ang_vel_components_est, axis=1)

# PLOT ERRORS attitude and angular velocity for all cases
plt.figure(figsize=(8, 5))
plt.semilogy(time_axis_best[:int(lengths_tot[best_index])], err_att_best[:int(lengths_tot[best_index])], label='Best Case', marker='o', markersize=5, linestyle='-')
plt.semilogy(time_axis_median[:int(lengths_tot[median_index])], err_att_median[:int(lengths_tot[median_index])], label='Median Case', marker='s', markersize=5, linestyle='--')
plt.semilogy(time_axis_worst[:int(lengths_tot[worst_index])], err_att_worst[:int(lengths_tot[worst_index])], label='Worst Case', marker='^', markersize=5, linestyle='-.')

plt.semilogy(time_axis_best[int(lengths_tot[best_index]):], err_att_best[int(lengths_tot[best_index]):], color='k', linewidth=1.5, marker='o', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')
plt.semilogy(time_axis_median[int(lengths_tot[median_index]):], err_att_median[int(lengths_tot[median_index]):], color='k', linewidth=1.5, marker='s', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')
plt.semilogy(time_axis_worst[int(lengths_tot[worst_index]):], err_att_worst[int(lengths_tot[worst_index]):], color='k', linewidth=1.5, marker='^', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')

plt.plot([], [], color='k', linestyle='-', label='Extrapolated Values')

plt.xlabel('Time (s)')
plt.ylabel('Error $p$ (deg)')
# plt.title('Attitude Estimation Error')
plt.legend()
plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
# plt.subplot(3,3,1)
plt.semilogy(time_axis_best[:int(lengths_tot[best_index])], err_om_best[:int(lengths_tot[best_index])], label='Best Case', marker='o', markersize=5, linestyle='-')
plt.semilogy(time_axis_median[:int(lengths_tot[median_index])], err_om_median[:int(lengths_tot[median_index])], label='Median Case', marker='s', markersize=5, linestyle='--')
plt.semilogy(time_axis_worst[:int(lengths_tot[worst_index])], err_om_worst[:int(lengths_tot[worst_index])], label='Worst Case', marker='^', markersize=5, linestyle='-.')

plt.semilogy(time_axis_best[int(lengths_tot[best_index]):], err_om_best[int(lengths_tot[best_index]):], color='k', linewidth=1.5, marker='o', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')
plt.semilogy(time_axis_median[int(lengths_tot[median_index]):], err_om_median[int(lengths_tot[median_index]):], color='k', linewidth=1.5, marker='s', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')
plt.semilogy(time_axis_worst[int(lengths_tot[worst_index]):], err_om_worst[int(lengths_tot[worst_index]):], color='k', linewidth=1.5, marker='^', markersize=5, markerfacecolor='grey', markeredgecolor='grey', linestyle='-')

plt.plot([], [], color='k', linestyle='-', label='Extrapolated Values')

plt.xlabel('Time (s)')
plt.ylabel('Error $\omega$ (deg/s)')
# plt.title('Angular Velocity Estimation Error')
plt.legend()
plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
plt.tight_layout()
plt.show()

# Plot loss as function of the interpolated time for all light curves in bins
loss_value_interp = np.array(loss_value_interp)
mask_bins = ~np.isnan(loss_value_interp) # only consider light curves with some extrapolation
loss_value_interp_masked = loss_value_interp[mask_bins]

plt.figure(figsize=(8, 5))
plt.bar((n_points-lengths_tot[mask_bins])*(duration/n_points), loss_value_interp_masked, width=duration/n_points*0.8, color = 'grey')
plt.xlabel('Extrapolated Time (s)')
plt.ylabel('Loss Value')
# Fix font labels
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
# plt.title('Loss Value vs Extrapolated Time')
# plt.legend()
plt.grid()
plt.show()

# from scipy.stats import binned_statistic

# # Your data
# loss_value_interp = np.array(loss_value_interp)
# mask = ~np.isnan(loss_value_interp)
# t = (n_points - lengths_tot[mask]) * (duration / n_points)
# loss = loss_value_interp[mask]

# # Bin the data
# n_bins = 20
# bin_edges = np.linspace(t.min(), t.max(), n_bins + 1)

# mean = binned_statistic(t, loss, statistic='mean', bins=bin_edges).statistic
# std = binned_statistic(t, loss, statistic='std', bins=bin_edges).statistic
# count = binned_statistic(t, loss, statistic='count', bins=bin_edges).statistic

# # Only keep bins with at least one data point
# valid = count > 0
# bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
# bin_centers = bin_centers[valid]
# mean = mean[valid]
# std = std[valid]

# # Plot
# plt.figure(figsize=(8, 5))
# plt.bar(bin_centers, mean, width=np.diff(bin_edges)[valid], color='steelblue', edgecolor='black', label='Mean Loss')
# plt.errorbar(bin_centers, mean, yerr=std, fmt='none', ecolor='red', capsize=3, label='±1 std')

# plt.xlabel('Extrapolated Time (s)')
# plt.ylabel('Loss Value')
# plt.legend()
# plt.grid(True, linestyle='--', alpha=0.5)
# plt.tight_layout()
# plt.show()
# Plot error per mrp and omega per point extrapolated
# plt.figure(figsize=(8, 5))
# for i in range(len(ERR_mrp)):
#     len_i = n_points - int(lengths_tot[i])
#     vect_i = np.array(np.arange(len_i)) * (duration/n_points)
#     if len(ERR_mrp[i]) > 0:
#         plt.scatter(vect_i, np.array(ERR_mrp[i]), label=f'LC {i+1}', alpha=0.6)
# plt.xlabel('Extrapolated Point Index')
# plt.ylabel('Geodesic Distance Error (deg)')
# plt.title('Geodesic Distance Error per Extrapolated Point')
# plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
# plt.legend()
# plt.show()

# Get light curve with max number of interpolated points
# max_extrap_index = 0
# for i in range(len(lengths_tot)):
#     if lengths_tot[i] < n_points:
#         if (n_points - int(lengths_tot[i])) > (n_points - int(lengths_tot[max_extrap_index])):
#             max_extrap_index = i

# err_att_extrap = np.linalg.norm(output_true[max_extrap_index][:, :3] - output_est[max_extrap_index][:, :3], axis=1)
# err_om_extrap = np.linalg.norm(np.degrees(omega_true[max_extrap_index]) - np.degrees(omega_est[max_extrap_index]), axis=1)
        
# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_trunk[max_extrap_index][int(lengths_tot[max_extrap_index]):]*std_t+mean_t, err_att_extrap[int(lengths_tot[max_extrap_index]):], 'k-o', markersize=5)
# plt.xlabel('Time (s)')
# plt.ylabel('MRP Error')
# plt.title(f'MRP Error for LC with Max Extrapolated Points (Index {max_extrap_index})')
# plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
# plt.show()

# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_trunk[max_extrap_index][int(lengths_tot[max_extrap_index]):]*std_t+mean_t, err_om_extrap[int(lengths_tot[max_extrap_index]):], 'k-o', markersize=5)
# plt.xlabel('Time (s)')
# plt.ylabel('Angular Velocity Error (deg/s)')
# plt.title(f'Angular Velocity Error for LC with Max Extrapolated Points (Index {max_extrap_index})')
# plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
# plt.show()

# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_trunk[max_extrap_index]*std_t+mean_t, err_att_extrap, 'k-o', markersize=5)
# plt.xlabel('Time (s)')
# plt.ylabel('MRP Error')
# plt.title(f'MRP Error for LC with Max Extrapolated Points (Index {max_extrap_index})')
# plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
# plt.show()

# plt.figure(figsize=(10, 7))
# plt.plot(time_vect_trunk[max_extrap_index]*std_t+mean_t, err_om_extrap, 'k-o', markersize=5)
# plt.xlabel('Time (s)')
# plt.ylabel('Angular Velocity Error (deg/s)')
# plt.title(f'Angular Velocity Error for LC with Max Extrapolated Points (Index {max_extrap_index})')
# plt.grid(True, which="both", ls="--", linewidth=0.5)  # grid for log scale
# plt.show()






