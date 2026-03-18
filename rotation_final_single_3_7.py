import numpy as np
import pandas as pd 
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# 🔥 强制 Mac 使用 TkAgg 后端，防止 3D 弹窗卡死或闪退
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 防止 Mac MKL 冲突
os.environ["OMP_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1"

# ================= 配置与工具 =================
BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY = 64, 50, 0.0001, 1e-4
CONFIDENCE_THRESHOLD = 0.5  

if torch.cuda.is_available(): device = torch.device("cuda")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): device = torch.device("mps")
else: device = torch.device("cpu")
print(f">>> Using device: {device}")

# --- 1. 核心特征工程：EMA 矩阵防抖 + 分段锁定局部坐标系 (重构为标准 3D 引擎坐标) ---
def convert_to_local_coordinates(X_raw, visualize_sample_idx=None):
    """
    更新逻辑：
    1. 计算连续原始坐标系并进行 EMA 平滑。
    2. 分段锁定机制 (Piecewise Constant Anchor): 12.5帧刷新
    3. 坐标轴分配: X=左右(水平), Y=高度(垂直), Z=前后
    """
    X_raw = X_raw.astype(np.float32)
    N, C, T = X_raw.shape
    X_local = np.zeros((N, 30, T), dtype=np.float32)
    
    ALPHA = 0.2 

    def apply_ema(data_seq, alpha):
        smoothed = np.zeros_like(data_seq)
        smoothed[:, 0, ...] = data_seq[:, 0, ...] 
        for t in range(1, T):
            smoothed[:, t, ...] = alpha * data_seq[:, t, ...] + (1 - alpha) * smoothed[:, t-1, ...]
        return smoothed

    def process_hand(palm, index, mid, pinky, tips, is_right_hand=False):
        tips_reshaped = tips.reshape(N, 5, 3, T)
        
        mid3 = tips_reshaped[:, 1:4, :, :]
        mid3_y = mid3[:, :, 1, :] 
        mid3_z = mid3[:, :, 2, :]
        
        sort_idx = np.argsort(mid3_y, axis=1)       
        top2_idx = sort_idx[:, 1:3, :]              
        
        top2_y = np.take_along_axis(mid3_y, top2_idx, axis=1)
        top2_z = np.take_along_axis(mid3_z, top2_idx, axis=1)
        
        syn_x = mid[:, 0, :]                        
        syn_y = np.mean(top2_y, axis=1)             
        syn_z = np.mean(top2_z, axis=1)             
        P_syn = np.stack([syn_x, syn_y, syn_z], axis=1) 
        
        # 建立 Z 轴：前方 (从手掌心指向正前方合成点)
        v_z_raw = P_syn - palm
        v_z_raw = v_z_raw / (np.linalg.norm(v_z_raw, axis=1, keepdims=True) + 1e-8)
        
        # 定义绝对天空方向
        global_up = np.zeros_like(v_z_raw)
        global_up[:, 1, :] = 1.0  
        
        # 建立 X 轴：左右 (天空 叉乘 前方)
        v_x_raw = np.cross(global_up, v_z_raw, axisa=1, axisb=1, axisc=1)
        v_x_raw = v_x_raw / (np.linalg.norm(v_x_raw, axis=1, keepdims=True) + 1e-8)
        
        # 建立 Y 轴：高度 (前方 叉乘 左右 = 穿过手背向下，数学修正反向确保向上)
        v_y_raw = np.cross(v_z_raw, v_x_raw, axisa=1, axisb=1, axisc=1)
        v_y_raw = v_y_raw / (np.linalg.norm(v_y_raw, axis=1, keepdims=True) + 1e-8)
        
        # 镜像右手：现在 X 是左右轴，反转 X 轴实现左右手统一
        if is_right_hand:
            v_x_raw = -v_x_raw
            
        v_x_T = np.transpose(v_x_raw, (0, 2, 1)) 
        v_y_T = np.transpose(v_y_raw, (0, 2, 1))
        v_z_T = np.transpose(v_z_raw, (0, 2, 1))
        R_T_raw = np.stack([v_x_T, v_y_T, v_z_T], axis=2) 
        
        R_T_smoothed = apply_ema(R_T_raw, ALPHA) 
        row_norms = np.linalg.norm(R_T_smoothed, axis=3, keepdims=True) + 1e-8
        R_T_smoothed = R_T_smoothed / row_norms 
        
        # 🚀 核心分段恒定坐标系 (每 12.5 帧刷新一次)
        R_fixed = np.zeros_like(R_T_smoothed) 
        half_t = T // 2  
        
        R_fixed[:, 0:half_t, :, :] = R_T_smoothed[:, 0:1, :, :]
        R_fixed[:, half_t:, :, :] = R_T_smoothed[:, half_t:half_t+1, :, :]
        
        if visualize_sample_idx is not None and visualize_sample_idx < N:
            plt.ion() 
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            start_idx = visualize_sample_idx
            play_length = 500  
            
            for idx in range(start_idx, min(start_idx + play_length, N)):
                ax.cla() 
                current_t = T - 1 
                o_x, o_y, o_z = palm[idx, 0, current_t], palm[idx, 1, current_t], palm[idx, 2, current_t]
                ax.scatter(o_x, o_y, o_z, c='k', marker='o', s=100, label='Palm Origin (Live)')
                
                vx, vy, vz = R_fixed[idx, current_t, 0, :], R_fixed[idx, current_t, 1, :], R_fixed[idx, current_t, 2, :]
                scale = 50.0  
                
                ax.quiver(o_x, o_y, o_z, vx[0], vx[1], vx[2], length=scale, color='r', linewidth=3) # X左右
                ax.quiver(o_x, o_y, o_z, vy[0], vy[1], vy[2], length=scale, color='g', linewidth=3) # Y高度
                ax.quiver(o_x, o_y, o_z, vz[0], vz[1], vz[2], length=scale, color='b', linewidth=3) # Z前方
                
                for i in range(5):
                    tx, ty, tz = tips_reshaped[idx, i, 0, current_t], tips_reshaped[idx, i, 1, current_t], tips_reshaped[idx, i, 2, current_t]
                    ax.scatter(tx, ty, tz, marker='^', s=60)
                    ax.plot([o_x, tx], [o_y, ty], [o_z, tz], color='gray', linestyle='--', alpha=0.5)
                    
                hand_str = "Right Hand" if is_right_hand else "Left Hand"
                ax.set_title(f"LIVE STREAM SIMULATION: {hand_str}\n(Anchor updates every 12.5 frames)")
                ax.set_xlim([o_x - 100, o_x + 100])
                ax.set_ylim([o_y - 100, o_y + 100])
                ax.set_zlim([o_z - 100, o_z + 100])
                
                fig.canvas.draw(); fig.canvas.flush_events(); plt.pause(0.01) 
            plt.ioff(); plt.close(fig) 
        
        tips_rel = tips_reshaped - palm[:, np.newaxis, :, :] 
        tips_rel = np.transpose(tips_rel, (0, 3, 2, 1)) 
        
        # 应用含有时间维度的旋转矩阵映射
        local_tips = np.einsum('ntoi,ntif->ntof', R_fixed, tips_rel) 
        
        local_flattened = np.transpose(local_tips, (0, 3, 2, 1)).reshape(N, 15, T)
        
        # 🔥 修正居中：Y 轴是高度 (索引 1, 4, 7, 10, 13)
        y_indices = np.arange(1, 15, 3) 
        y_mean = np.mean(local_flattened[:, y_indices, :], axis=1, keepdims=True)
        local_flattened[:, y_indices, :] -= y_mean
        
        return local_flattened

    print(f"    -> Processing Left Hand Local Frame (Piecewise Anchor, 12.5f refresh)...")
    X_local[:, 0:15, :] = process_hand(
        palm=X_raw[:, 30:33, :], index=X_raw[:, 3:6, :], 
        mid=X_raw[:, 6:9, :], pinky=X_raw[:, 12:15, :], tips=X_raw[:, 0:15, :], is_right_hand=False 
    )
    print(f"    -> Processing Right Hand Local Frame (Piecewise Anchor, 12.5f refresh)...")
    X_local[:, 15:30, :] = process_hand(
        palm=X_raw[:, 33:36, :], index=X_raw[:, 18:21, :], 
        mid=X_raw[:, 21:24, :], pinky=X_raw[:, 27:30, :], tips=X_raw[:, 15:30, :], is_right_hand=True  
    )
    return X_local 

# ================= 2. 衔接模块：双倍数据增强 =================
def get_universal_hand_data(X_proc_30, Y_raw, W_raw):
    X_L = X_proc_30[:, 0:15, :]
    Y_L = Y_raw.copy()
    Y_L[Y_L >= 5] = 5 
    
    X_R = X_proc_30[:, 15:30, :]
    Y_R = Y_raw.copy()
    mask_r = (Y_R >= 5) & (Y_R <= 9) 
    Y_R_new = np.full_like(Y_R, 5) 
    Y_R_new[mask_r] = Y_R[mask_r] - 5 
    
    X_univ = np.concatenate([X_L, X_R], axis=0)
    Y_univ = np.concatenate([Y_L, Y_R_new], axis=0)
    W_univ = np.concatenate([W_raw, W_raw], axis=0)
    
    return X_univ, Y_univ, W_univ

# ================= 3. 裁判员逻辑 =================
def arbitrate_tap_batch(logits_l, logits_r, threshold=CONFIDENCE_THRESHOLD):
    probs_l = F.softmax(logits_l, dim=1)
    probs_r = F.softmax(logits_r, dim=1)
    max_p_l, pred_l = torch.max(probs_l, 1)
    max_p_r, pred_r = torch.max(probs_r, 1)
    
    final_preds = []
    NON_TAP_LOCAL = 5 
    
    for i in range(len(pred_l)):
        p_l, act_l = max_p_l[i].item(), pred_l[i].item()
        p_r, act_r = max_p_r[i].item(), pred_r[i].item()
        
        is_l_tapping = (act_l != NON_TAP_LOCAL) and (p_l > threshold)
        is_r_tapping = (act_r != NON_TAP_LOCAL) and (p_r > threshold)
        
        if is_l_tapping and not is_r_tapping:
            final_preds.append(act_l)
        elif not is_l_tapping and is_r_tapping:
            final_preds.append(act_r + 5)
        elif is_l_tapping and is_r_tapping:
            if p_l >= p_r:
                final_preds.append(act_l)
            else:
                final_preds.append(act_r + 5)
        else:
            final_preds.append(10)
                
    return np.array(final_preds)

# ================= 4. 深度诊断工具 =================
def analyze_error_details(y_true, y_pred, target_names, top_n=20):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(target_names))))
    print(f"\n{'='*20} 🔍 深度错误分析报告 (Deep Error Analysis) {'='*20}")
    print("\n[1. 完整混淆矩阵表格]")
    df_cm = pd.DataFrame(cm, index=[f"True_{n}" for n in target_names], columns=[f"Pred_{n}" for n in target_names])
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_cm)
    
    print(f"\n[2. 最频繁的错误 TOP {top_n}] (谁被错认成了谁?)")
    errors = []
    for i in range(len(target_names)):
        for j in range(len(target_names)):
            if i != j and cm[i, j] > 0: 
                errors.append({'True': target_names[i], 'Pred': target_names[j], 'Count': cm[i, j], 'Rate': cm[i, j] / (cm[i, :].sum() + 1e-9)})
    errors.sort(key=lambda x: x['Count'], reverse=True)
    for k, err in enumerate(errors[:top_n]):
        print(f"   {k+1}. 真凶是 [{err['True']}] --> 被误判为 <{err['Pred']}> : {err['Count']} 次 (占该手指的 {err['Rate']:.1%})")

# ================= 5. 单手模型定义 (15输入, 6输出) =================
class HandCNN(nn.Module):
    def __init__(self):
        super(HandCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(15, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=7, padding=3), 
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(128, 256, kernel_size=7, padding=3), 
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.fc = nn.Sequential(
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), 
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), 
            nn.Linear(128, 6) 
        )
    def forward(self, x): return self.fc(self.features(x))

# ================= 6. 训练通用单手模型 =================
# ================= 6. 训练通用单手模型 =================
def train_universal_model(X_proc_30, Y_full, W_full, device):
    print(f"\n{'='*20} Training Universal Hand Model on 100% Data (16x Grid 3D Rotation) {'='*20}")
    
    # 获取双倍基础数据 (左右手合并)
    X_univ_base, Y_univ_base, W_univ_base = get_universal_hand_data(X_proc_30, Y_full, W_full)
    
    # 🔥🔥🔥 核心 25倍 3D 网格化旋转增强 (Z轴与X轴) 🔥🔥🔥
    print("    -> Applying 25x Grid 3D Rotation (Z-axis: 0,5,10,15,20° | X-axis: 0,5,10,15,20°)...")
    N_base = len(X_univ_base)
    T_frames = X_univ_base.shape[2]
    
    # 重塑为 5根手指 x 3个坐标轴，方便矩阵乘法
    X_base_5x3 = X_univ_base.reshape(N_base, 5, 3, T_frames)
    
    # 定义你要的确定性旋转角度
    angles_z = [0, 5, 10, 15, 20] # Z轴：控制左右倾斜 (正角度 = 小拇指侧下降)
    angles_x = [0, 5, 10, 15, 20] # X轴：控制前后俯仰 (正角度 = 指尖向下压)
    
    X_aug_list, Y_aug_list, W_aug_list = [], [], []
    
    for az in angles_z:
        for ax in angles_x:
            # 如果都不旋转，直接存入原数据
            if az == 0 and ax == 0:
                X_aug_list.append(X_univ_base)
                Y_aug_list.append(Y_univ_base)
                W_aug_list.append(W_univ_base)
                continue
                
            rad_z = np.radians(az)
            rad_x = np.radians(ax)
            
            # 因为角度是对所有样本固定的，我们只需要算出一个全局旋转矩阵 R 即可
            cx, sx = np.cos(rad_x), np.sin(rad_x)
            cz, sz = np.cos(rad_z), np.sin(rad_z)
            
            # X 轴旋转矩阵 (俯仰)
            Rx = np.array([[1, 0, 0],
                           [0, cx, -sx],
                           [0, sx, cx]])
            
            # Z 轴旋转矩阵 (翻滚)
            Rz = np.array([[cz, -sz, 0],
                           [sz, cz, 0],
                           [0, 0, 1]])
            
            # 组合为整体旋转矩阵 R = Rz @ Rx
            R = Rz @ Rx
            
            # 应用旋转 (R是3x3, X是N_base x 5 x 3 x T) -> 输出同样形状
            X_rot = np.einsum('ij, nfjt -> nfit', R, X_base_5x3)
            
            X_aug_list.append(X_rot.reshape(N_base, 15, T_frames))
            Y_aug_list.append(Y_univ_base)
            W_aug_list.append(W_univ_base)
            
    # 💥 把 16 份数据无情地砸在一起！
    X_univ = np.concatenate(X_aug_list, axis=0)
    Y_univ = np.concatenate(Y_aug_list, axis=0)
    W_univ = np.concatenate(W_aug_list, axis=0)
    
    print(f"    -> Data size violently expanded from {N_base} to {len(X_univ)} samples!")
    # 🔥🔥🔥 增强完毕 🔥🔥🔥
    
    MEAN, STD = X_univ.mean(), X_univ.std()
    X_norm = (X_univ - MEAN) / (STD + 1e-8)
    
    np.save('mean_univ_rotation.npy', MEAN)
    np.save('std_univ_rotation.npy', STD)
    
    # 划分出15%仅仅用来监控训练过程防止过拟合
    idx_tr, idx_val = train_test_split(np.arange(len(Y_univ)), test_size=0.15, stratify=Y_univ, random_state=42)
    
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_norm[idx_tr]), torch.from_numpy(Y_univ[idx_tr]), torch.from_numpy(W_univ[idx_tr])), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_norm[idx_val]), torch.from_numpy(Y_univ[idx_val]), torch.from_numpy(W_univ[idx_val])), batch_size=BATCH_SIZE)
    
    model = HandCNN().to(device)
    
    unique_y = np.unique(Y_univ)
    weights = compute_class_weight('balanced', classes=unique_y, y=Y_univ).astype(np.float32)
    weights[5] *= 1.5 

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights).to(device), reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    best_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        for img, lbl, wgh in train_loader:
            img, lbl, wgh = img.float().to(device), lbl.to(device), wgh.float().to(device)
            optimizer.zero_grad()
            loss = (criterion(model(img), lbl) * wgh).mean()
            loss.backward(); optimizer.step()
        
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for img, lbl, _ in val_loader:
                img, lbl = img.float().to(device), lbl.to(device)
                _, pred = torch.max(model(img), 1)
                total += lbl.size(0); correct += (pred == lbl).sum().item()
        
        acc = 100 * correct / total
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'model_univ_rotation.pth')
            
        print(f"    Epoch {epoch+1:02d}/{EPOCHS} | Val Acc: {acc:.2f}% | Best Acc: {best_acc:.2f}%")
        
    print(f"\n>>> Universal Model Best Acc: {best_acc:.2f}%")
# ================= 主程序 =================
if __name__ == "__main__":
    
    WINDOW_SIZE = 25  
    DATA_ANCHOR = "Changsung2" 
    
    # 🧑 完整名单
    subject_names = {
        0: 'Yeonsu', 1: 'Yohan', 2: 'Youngin', 3: 'Changsung', 4: 'Youngseok',
        5: 'Wenqing', 6: 'Martin', 7: 'Kyunghwan', 8: 'Changsung2'
    }

    print(f">>> [1] Loading All Data using '{DATA_ANCHOR}' files to reconstruct the Full Database...")
    try:
        X_part1 = np.load(f'X_train_raw_{DATA_ANCHOR}_{WINDOW_SIZE}.npy')
        Y_part1 = np.load(f'Y_train_{DATA_ANCHOR}_{WINDOW_SIZE}.npy').astype(np.int64)
        W_part1 = np.load(f'W_train_{DATA_ANCHOR}_{WINDOW_SIZE}.npy').astype(np.float32)
        S_part1 = np.load(f'S_train_{DATA_ANCHOR}_{WINDOW_SIZE}.npy').astype(np.int64)

        X_part2 = np.load(f'X_test_raw_{DATA_ANCHOR}_{WINDOW_SIZE}.npy')
        Y_part2 = np.load(f'Y_test_{DATA_ANCHOR}_{WINDOW_SIZE}.npy').astype(np.int64)
        S_part2 = np.load(f'S_test_{DATA_ANCHOR}_{WINDOW_SIZE}.npy').astype(np.int64)
        W_part2 = np.ones(len(Y_part2), dtype=np.float32) 
    except FileNotFoundError:
        print(f"❌ 找不到文件！请确认你先运行了最新的 Data_combine.py 并且生成了名为 {DATA_ANCHOR} 的文件！")
        exit()

    # 🔥 100% 全部进入训练池！
    X_all = np.concatenate([X_part1, X_part2])
    Y_all = np.concatenate([Y_part1, Y_part2])
    W_all = np.concatenate([W_part1, W_part2])
    S_all = np.concatenate([S_part1, S_part2])

    print(f"\n>>> Total Global Data Size (100% Used For Training): {len(Y_all)} samples")

    # --- 全局物理特征提取 ---
    print("\n>>> Applying EMA + Frame-0 Lock to 100% Data...")
    X_all_proc_30 = convert_to_local_coordinates(X_all)

    # --- 训练通用模型 (使用所有数据) ---
    train_universal_model(X_all_proc_30, Y_all, W_all, device)

    # --- 评估报告（拟合度检查 Fit Check）---
    print("\n" + "="*60)
    print(">>> [Fit Evaluation] Verifying the model on the SAME 100% Data it just learned")
    print("="*60)
    plt.close('all')

    model_univ = HandCNN().to(device)
    model_univ.load_state_dict(torch.load('model_univ_rotation.pth'))
    model_univ.eval()
    
    mean_univ, std_univ = np.load('mean_univ_rotation.npy'), np.load('std_univ_rotation.npy')
    
    names_11 = ['L_Thumb','L_Index','L_Mid','L_Ring','L_Pinky', 'R_Thumb','R_Index','R_Mid','R_Ring','R_Pinky', 'Non-Tap']
    
    all_global_preds = []
    all_global_labels = []

    unique_subjects = np.unique(S_all)
    for sid in sorted(unique_subjects):
        person_name = subject_names.get(sid, f"Subject_{sid}")
        print(f"\n{'*'*20} 🧑 Fit Check: {person_name} (ID: {sid}) {'*'*20}")
        
        mask = (S_all == sid)
        X_sub_proc_30 = X_all_proc_30[mask]
        Y_sub_gt = Y_all[mask]
        
        X_in_L = X_sub_proc_30[:, 0:15, :]
        X_in_L = (X_in_L - mean_univ) / (std_univ + 1e-8)
        
        X_in_R = X_sub_proc_30[:, 15:30, :]
        X_in_R = (X_in_R - mean_univ) / (std_univ + 1e-8)
        
        test_loader = DataLoader(TensorDataset(torch.from_numpy(X_in_L), torch.from_numpy(X_in_R), torch.from_numpy(Y_sub_gt)), batch_size=BATCH_SIZE)
        
        sub_preds, sub_labels = [], []
        with torch.no_grad():
            for x_l, x_r, y_gt in test_loader:
                x_l, x_r = x_l.float().to(device), x_r.float().to(device)
                
                out_l = model_univ(x_l)
                out_r = model_univ(x_r)
                
                batch_preds = arbitrate_tap_batch(out_l, out_r, threshold=CONFIDENCE_THRESHOLD)
                sub_preds.extend(batch_preds)
                sub_labels.extend(y_gt.numpy())
        
        sub_acc = accuracy_score(sub_labels, sub_preds)
        print(f"✅ {person_name}'s Fit Accuracy: {sub_acc:.2%}")
        
        present_labels = np.unique(sub_labels).tolist()
        present_names = [names_11[i] for i in present_labels]
        print(classification_report(sub_labels, sub_preds, labels=present_labels, target_names=present_names, zero_division=0))
        
        all_global_preds.extend(sub_preds)
        all_global_labels.extend(sub_labels)

    print("\n" + "="*60)
    global_acc = accuracy_score(all_global_labels, all_global_preds)
    print(f"🌍 GLOBAL FIT ACCURACY (100% Training Data): {global_acc:.2%}")
    print("="*60)

    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(all_global_labels, all_global_preds, labels=list(range(11)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=names_11, yticklabels=names_11)
    plt.title(f'Universal Dual-Model Fit Evaluation (100% Train Data)\nOverall Accuracy: {global_acc:.2%}')
    plt.ylabel('True Label'); plt.xlabel('Predicted Label')
    plt.savefig('result_univ_dual_fit_100.png')
    
    analyze_error_details(all_global_labels, all_global_preds, names_11)
    print(">>> Done! Heatmap saved as result_univ_dual_fit_100.png")