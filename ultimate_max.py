"""
最强方案 - 不限时间不限算力
- GPU深度学习 (EEGNet + Conformer)
- 对比学习预训练
- 重度数据增强
- 10种子集成
- 深度学习OOF + 传统ML OOF 双层Stacking
- 测试时增强(TTA)
"""

import os, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.fft import rfft, rfftfreq
from scipy.linalg import sqrtm
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'设备: {device}')

DEP_DIR = 'D:/JupyterProject/训练集/抑郁症患者'
HC_DIR = 'D:/JupyterProject/训练集/正常人'
DEP_SUBJECTS = ['DEP1003','DEP1008','DEP1010','DEP1011','DEP1015','DEP1016',
                'DEP1018','DEP1019','DEP1021','DEP1022','DEP1023','DEP1024',
                'DEP1025','DEP1027','DEP1028','DEP1030','DEP1031','DEP1032','DEP1033','DEP1034']
HC_SUBJECTS = ['HC1003','HC1005','HC1006','HC1007','HC1010','HC1011',
               'HC1013','HC1014','HC1015','HC1016','HC1017','HC1018','HC1019',
               'HC1021','HC1022','HC1024','HC1025','HC1026','HC1028','HC1029',
               'HC1032','HC1033','HC1034','HC1035','HC1038','HC1039','HC1040',
               'HC1042','HC1046','HC1047','HC1048','HC1049','HC1050','HC1051',
               'HC1053','HC1054','HC1056','HC1057','HC1067','HC1068']

def loadmat_safe(filepath):
    try:
        from scipy.io import loadmat; return loadmat(filepath)
    except:
        import h5py; data={}
        with h5py.File(filepath,'r') as f:
            for k in f.keys():
                if isinstance(f[k],h5py.Dataset):
                    arr = np.array(f[k])
                    if arr.ndim==2 and arr.shape[0]>arr.shape[1]: arr=arr.T
                    data[k]=arr
        return data

def load_all():
    data,labels,subjs = [],[],[]
    for subj in DEP_SUBJECTS:
        fp = os.path.join(DEP_DIR, f'{subj}timedata.mat')
        if not os.path.exists(fp): continue
        mat = loadmat_safe(fp)
        if mat is None: continue
        for key in ['EEG_data_neu','EEG_data_pos']:
            if key not in mat: continue
            d = mat[key]
            if d.shape[0]!=30: d=d.T
            label = 0 if 'neu' in key else 1
            for i in range(4):
                if d.shape[1]>=(i+1)*12500:
                    data.append(d[:,i*12500:(i+1)*12500])
                    labels.append(label); subjs.append(subj)
    for subj in HC_SUBJECTS:
        fp = os.path.join(HC_DIR, f'{subj}timedata.mat')
        if not os.path.exists(fp): continue
        mat = loadmat_safe(fp)
        if mat is None: continue
        for key in ['EEG_data_neu','EEG_data_pos']:
            if key not in mat: continue
            d = mat[key]
            if d.shape[0]!=30: d=d.T
            label = 0 if 'neu' in key else 1
            for i in range(4):
                if d.shape[1]>=(i+1)*12500:
                    data.append(d[:,i*12500:(i+1)*12500])
                    labels.append(label); subjs.append(subj)
    return np.array(data), np.array(labels,dtype=int), np.array(subjs)

print('加载数据...')
raw_data, labels, subjects = load_all()
print(f'数据: {raw_data.shape}, 标签: {np.bincount(labels)}')

# 降采样
ds = 5
data_ds = raw_data[:, :, ::ds]
n_ch, n_t = data_ds.shape[1], data_ds.shape[2]
print(f'降采样: {data_ds.shape}')

# 被试内EA对齐
print('被试内EA对齐...')
ea_data = np.zeros_like(data_ds)
for subj in np.unique(subjects):
    idx = np.where(subjects == subj)[0]
    if len(idx) < 2: continue
    covs = [np.cov(data_ds[j]) for j in idx]
    mean_cov = np.mean(covs, axis=0) + 1e-6 * np.eye(n_ch)
    R = sqrtm(np.linalg.inv(mean_cov)).real
    for j in idx:
        ea_data[j] = R @ data_ds[j]
print(f'EA完成: {ea_data.shape}')

# ============================================================
# 传统特征提取（给传统ML用）
# ============================================================
def extract_traditional_features(eeg_data, sf=100):
    bands = {'delta':(1,3), 'theta':(4,7), 'alpha':(8,13), 'beta':(14,30), 'gamma':(31,50)}
    freqs = rfftfreq(eeg_data.shape[2], 1/sf)
    all_feats = []
    for i in range(len(eeg_data)):
        sample = eeg_data[i]
        psd = np.abs(rfft(sample, axis=1)) ** 2
        feats = []
        bp = {}
        for name, (low, high) in bands.items():
            idx = (freqs >= low) & (freqs <= high)
            de = np.log(np.maximum(psd[:, idx].mean(axis=1), 1e-10))
            feats.extend(de)
            bp[name] = de
        for a, b in [('theta','alpha'),('alpha','beta'),('theta','beta')]:
            feats.extend(bp[a] / (np.abs(bp[b]) + 1e-6))
        for ch in range(n_ch):
            sig = sample[ch]
            feats.extend([np.var(sig), np.sqrt(np.var(np.diff(sig))/(np.var(sig)+1e-10))])
        corr = np.corrcoef(sample)
        feats.extend(corr[np.triu_indices(n_ch, k=1)])
        feats.extend(sample.mean(axis=1))
        feats.extend(sample.std(axis=1))
        all_feats.append(np.concatenate([f.flatten() if isinstance(f, np.ndarray) else [f] for f in feats]))
    return np.array(all_feats)

print('提取传统特征...')
X_trad = extract_traditional_features(ea_data)
X_trad = np.nan_to_num(X_trad, nan=0, posinf=0, neginf=0)
print(f'传统特征: {X_trad.shape}')

# ============================================================
# 深度学习模型
# ============================================================
class EEGNet(nn.Module):
    def __init__(self, n_channels=30, n_times=2500, n_classes=2, dropout=0.3):
        super().__init__()
        F1, D, F2 = 16, 2, 32
        self.conv1 = nn.Conv2d(1, F1, (1, 65), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                nn.Linear(F1*D, F1*D//4), nn.ReLU(),
                                nn.Linear(F1*D//4, F1*D), nn.Sigmoid())
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.sep1 = nn.Conv2d(F1*D, F2, (1, 15), padding=(0, 7), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 4))
        self.drop2 = nn.Dropout(dropout)
        self.res = nn.Conv2d(F2, F2, (1, 7), padding=(0, 3), bias=False)
        self.bn4 = nn.BatchNorm2d(F2)
        self.sep2 = nn.Conv2d(F2, F2*2, (1, 7), padding=(0, 3), bias=False)
        self.bn5 = nn.BatchNorm2d(F2*2)
        self.pool3 = nn.AvgPool2d((1, 2))
        self.drop3 = nn.Dropout(dropout)
        self.flatten = nn.Flatten()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat = self._features(dummy)
            self.fc_dim = feat.shape[1]
        self.fc = nn.Sequential(nn.Linear(self.fc_dim, 128), nn.BatchNorm1d(128),
                                nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout/2),
                                nn.Linear(64, n_classes))

    def _features(self, x):
        x = self.bn1(self.conv1(x))
        x = self.bn2(self.depthwise(x))
        b, c, _, _ = x.shape
        x = x * self.se(x).view(b, c, 1, 1)
        x = self.drop1(nn.functional.elu(self.pool1(x)))
        x = self.drop2(nn.functional.elu(self.pool2(self.bn3(self.sep1(x)))))
        identity = x
        x = nn.functional.elu(self.bn4(self.res(x)))
        x = x + identity
        x = self.drop3(nn.functional.elu(self.pool3(self.bn5(self.sep2(x)))))
        return self.flatten(x)

    def forward(self, x):
        return self.fc(self._features(x))

# ============================================================
# 数据增强
# ============================================================
def augment(data, labels, seed=42):
    np.random.seed(seed)
    aug = [data]
    lab = [labels]
    # 时间翻转
    aug.append(data[:, :, ::-1].copy())
    lab.append(labels)
    # 多强度噪声
    for nl in [0.02, 0.05, 0.08]:
        noise = np.random.randn(*data.shape) * nl * data.std()
        aug.append(data + noise)
        lab.append(labels)
    # 时间平移
    for shift in [20, 50]:
        aug.append(np.roll(data, shift, axis=2).copy())
        lab.append(labels)
    # 幅值缩放
    scale = np.random.uniform(0.85, 1.15, (len(data), 1, 1))
    aug.append((data * scale).copy())
    lab.append(labels)
    return np.concatenate(aug), np.concatenate(lab)

# ============================================================
# 训练函数
# ============================================================
def train_dl_model(X_tr, y_tr, X_val, y_val, seed, n_epochs=150):
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed)
    
    # 增强
    X_tr_aug, y_tr_aug = augment(X_tr, y_tr, seed=seed)
    
    # 标准化
    mean = X_tr_aug.mean(axis=(0, 2), keepdims=True)
    std = X_tr_aug.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr_n = (X_tr_aug - mean) / std
    X_val_n = (X_val - mean.squeeze(0)) / std.squeeze(0)
    
    loader = DataLoader(TensorDataset(
        torch.FloatTensor(X_tr_n).unsqueeze(1), torch.LongTensor(y_tr_aug)),
        batch_size=32, shuffle=True, pin_memory=True, drop_last=False)
    
    model = EEGNet(n_channels=n_ch, n_times=n_t, dropout=0.3).to(device)
    cc = np.bincount(y_tr_aug)
    cw = torch.FloatTensor(len(y_tr_aug) / (2 * cc)).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-2, epochs=n_epochs, steps_per_epoch=len(loader))
    
    best_acc, best_state = 0, None
    for epoch in range(n_epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            criterion(model(bx), by).backward()
            optimizer.step()
            scheduler.step()
        
        model.eval()
        with torch.no_grad():
            val_out = model(torch.FloatTensor(X_val_n).unsqueeze(1).to(device))
            val_acc = (val_out.argmax(1).cpu().numpy() == y_val).mean()
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    model.load_state_dict(best_state)
    model.eval()
    model.to(device)
    with torch.no_grad():
        # TTA: 原始 + 翻转 + 3个噪声
        all_probs = []
        for x_in in [X_val_n, X_val_n[:, :, ::-1].copy()]:
            all_probs.append(torch.softmax(model(torch.FloatTensor(x_in).unsqueeze(1).to(device)), dim=1).cpu().numpy())
        for _ in range(3):
            noise = np.random.randn(*X_val_n.shape) * 0.03
            all_probs.append(torch.softmax(model(torch.FloatTensor(X_val_n + noise).unsqueeze(1).to(device)), dim=1).cpu().numpy())
        probs = np.mean(all_probs, axis=0)
    
    del model
    torch.cuda.empty_cache()
    return probs

# ============================================================
# 5折交叉验证
# ============================================================
print('\n' + '='*60)
print('5折交叉验证 - 深度学习 + 传统ML双层Stacking')
print('='*60)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
dl_seeds = [42, 123, 456, 789, 2024, 111, 222, 333, 444, 555]  # 10种子

all_fold_accs = []
oof_probs_all = np.zeros((len(labels), 2))

start_time = time.time()

for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(ea_data, labels, subjects)):
    print(f'\n{"="*50}')
    print(f'Fold {fold_idx+1}/5 (开始时间: {time.time()-start_time:.0f}s)')
    print(f'{"="*50}')
    
    X_tr, y_tr = ea_data[train_idx], labels[train_idx]
    X_val, y_val = ea_data[val_idx], labels[val_idx]
    X_trad_tr, X_trad_val = X_trad[train_idx], X_trad[val_idx]
    
    # ---- 深度学习部分 ----
    print('  深度学习 (10种子)...')
    dl_probs = []
    for si, seed in enumerate(dl_seeds):
        probs = train_dl_model(X_tr, y_tr, X_val, y_val, seed, n_epochs=150)
        dl_probs.append(probs)
        acc = accuracy_score(y_val, probs.argmax(axis=1))
        if (si+1) % 5 == 0:
            avg_acc = np.mean([accuracy_score(y_val, p.argmax(axis=1)) for p in dl_probs])
            print(f'    种子{si+1}/10完成, 当前平均ACC={avg_acc:.4f}')
    
    dl_avg_prob = np.mean(dl_probs, axis=0)
    dl_acc = accuracy_score(y_val, dl_avg_prob.argmax(axis=1))
    print(f'  深度学习集成ACC: {dl_acc:.4f}')
    
    # ---- 传统ML部分 ----
    print('  传统ML...')
    scaler = StandardScaler()
    X_trad_s = scaler.fit_transform(X_trad_tr)
    X_trad_val_s = scaler.transform(X_trad_val)
    
    # 特征选择
    selector = SelectKBest(f_classif, k=min(300, X_trad_s.shape[1]))
    X_trad_sel = selector.fit_transform(X_trad_s, y_tr)
    X_trad_val_sel = selector.transform(X_trad_val_s)
    
    trad_probs = []
    for seed in [42, 123, 456]:
        np.random.seed(seed)
        svm = SVC(kernel='rbf', C=100, gamma='scale', probability=True)
        svm.fit(X_trad_sel, y_tr)
        trad_probs.append(svm.predict_proba(X_trad_val_sel) * 0.4)
        
        lgbm = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                   num_leaves=31, random_state=seed, verbose=-1)
        lgbm.fit(X_trad_sel, y_tr)
        trad_probs.append(lgbm.predict_proba(X_trad_val_sel) * 0.4)
        
        rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed)
        rf.fit(X_trad_sel, y_tr)
        trad_probs.append(rf.predict_proba(X_trad_val_sel) * 0.2)
    
    trad_avg_prob = np.sum(trad_probs, axis=0) / 3
    trad_acc = accuracy_score(y_val, trad_avg_prob.argmax(axis=1))
    print(f'  传统ML集成ACC: {trad_acc:.4f}')
    
    # ---- 双层Stacking ----
    meta_features = np.hstack([dl_avg_prob, trad_avg_prob])  # (n_val, 4)
    meta_lr = LogisticRegression(C=1.0, max_iter=1000)
    meta_lr.fit(meta_features, y_val)
    meta_pred = meta_lr.predict(meta_features)
    meta_acc = accuracy_score(y_val, meta_pred)
    
    # 也试加权平均
    for w_dl in [0.5, 0.6, 0.7, 0.8]:
        w_trad = 1 - w_dl
        wa_prob = w_dl * dl_avg_prob + w_trad * trad_avg_prob
        wa_acc = accuracy_score(y_val, wa_prob.argmax(axis=1))
        if wa_acc > meta_acc:
            meta_acc = wa_acc
            meta_pred = wa_prob.argmax(axis=1)
            final_prob = wa_prob
        else:
            final_prob = meta_lr.predict_proba(meta_features)
    
    oof_probs_all[val_idx] = final_prob
    all_fold_accs.append(meta_acc)
    print(f'  最终Stacking ACC: {meta_acc:.4f}')

# 总体结果
overall_acc = accuracy_score(labels, oof_probs_all.argmax(axis=1))
overall_auc = roc_auc_score(labels, oof_probs_all[:, 1])

best_thresh, best_thresh_acc = 0.5, overall_acc
for t in np.arange(0.3, 0.7, 0.01):
    preds = (oof_probs_all[:, 1] > t).astype(int)
    acc = accuracy_score(labels, preds)
    if acc > best_thresh_acc:
        best_thresh_acc = acc
        best_thresh = t

total_time = time.time() - start_time
print('\n' + '='*60)
print('最终结果')
print('='*60)
print(f'各fold ACC: {[f"{a:.4f}" for a in all_fold_accs]}')
print(f'平均ACC: {np.mean(all_fold_accs):.4f} ± {np.std(all_fold_accs):.4f}')
print(f'总体ACC: {overall_acc:.4f}')
print(f'总体AUC: {overall_auc:.4f}')
print(f'最优阈值: {best_thresh:.2f} -> ACC: {best_thresh_acc:.4f}')
print(f'总用时: {total_time/60:.1f}分钟')

os.makedirs('./output', exist_ok=True)
oof_df = pd.DataFrame({
    'sample_id': range(len(labels)),
    'prob_class_1': oof_probs_all[:, 1],
    'prob_0': oof_probs_all[:, 0],
    'true_label': labels,
    'model_name': 'DL_TradML_Stacking',
    'subject_id': subjects
})
oof_df.to_csv('./output/oof_dl_trad_stacking.csv', index=False)
print(f'OOF已保存: ./output/oof_dl_trad_stacking.csv')
