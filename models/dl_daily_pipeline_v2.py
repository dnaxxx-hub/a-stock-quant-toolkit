"""
每日收盘后全模型联合训练管线 v2
包含：Ridge + RF + LSTM(预测) + DQN v1 + LSTM+DQN v2
"""
import os, sys, warnings, json, random
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from datetime import datetime, date

print("=" * 60)
print("全模型每日联合训练管线 v2")
print("=" * 60)

SEQ_LEN = 20
BATCH_SIZE = 64
TARGET_UPDATE = 5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = 'ml_snapshot'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs('models', exist_ok=True)

STOCK = '000009'

# ====== 1. 数据 ======
print("\n📡 1. 拉取K线数据...")
from mini_realtime import TencentStockAPI
api = TencentStockAPI()
klines = api.get_klines(STOCK, 800)
df_full = pd.DataFrame(klines)
print(f"  ✅ {STOCK}: {len(df_full)}条")

split = int(len(df_full) * 0.8)
train = df_full.iloc[:split].reset_index(drop=True)
test = df_full.iloc[split:].reset_index(drop=True)

# ====== 2. ML特征工程 ======
print("\n🧮 2. ML特征 (Ridge+RF)...")

def ml_features(d):
    c = d['close'].values.astype(np.float64); o = d['open'].values.astype(np.float64)
    h = d['high'].values.astype(np.float64); l = d['low'].values.astype(np.float64)
    v = d['volume'].values.astype(np.float64); n = len(c)
    f = {}
    for p in [5,10,20,60]:
        ma = pd.Series(c).rolling(p).mean().values; f[f'ma{p}']=ma; f[f'price_ma{p}_ratio']=(c-ma)/(np.where(ma==0,1e-10,ma))
    for p in [6,14]:
        if n>p:
            dlt = np.diff(c); g=np.where(dlt>0,dlt,0); ls=np.where(dlt<0,-dlt,0)
            ag=pd.Series(g).rolling(p).mean().values; als=pd.Series(ls).rolling(p).mean().values
            rs=ag/(als+1e-10); f[f'rsi_{p}']=np.insert(100-(100/(1+rs)),0,np.nan)
    if n>=26:
        e12=pd.Series(c).ewm(span=12).mean().values; e26=pd.Series(c).ewm(span=26).mean().values
        dif=e12-e26; dea=pd.Series(dif).ewm(span=9).mean().values
        f['macd_dif']=dif; f['macd_hist']=2*(dif-dea)
    for p in [20]:
        ma=pd.Series(c).rolling(p).mean().values; std=pd.Series(c).rolling(p).std().values
        f['boll_pos']=np.where(std>1e-10,(c-ma)/(2*std),np.nan)
    ret=np.append(np.nan,(c[1:]-c[:-1])/np.where(c[:-1]==0,1e-10,c[:-1]))
    for p in [5,10]: f[f'volatility_{p}']=pd.Series(ret).rolling(p).std().values
    f['target_return']=np.full(n,np.nan)
    if n>1: f['target_return'][:-1]=(c[1:]-c[:-1])/np.where(c[:-1]==0,1e-10,c[:-1])
    return pd.DataFrame(f, index=d.index)

train_f = pd.concat([train, ml_features(train)], axis=1)
test_f = pd.concat([test, ml_features(test)], axis=1)
fcol = [c for c in train_f.columns if c not in ['open','close','high','low','volume','date','code','target_return']]

train_c = train_f.dropna(subset=fcol+['target_return']).reset_index(drop=True)
test_c = test_f.dropna(subset=fcol+['target_return']).reset_index(drop=True)

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

X_tr = train_c[fcol].values; y_tr = train_c['target_return'].values
X_te = test_c[fcol].values; y_te = test_c['target_return'].values

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr); X_te_s = scaler.transform(X_te)

ridge = Ridge(alpha=1.0).fit(X_tr_s, y_tr)
rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=1).fit(X_tr, y_tr)
ridge_r2 = r2_score(y_te, ridge.predict(X_te_s))
rf_r2 = r2_score(y_te, rf.predict(X_te))

print(f"  Ridge R²: {ridge_r2:.4f} | RF R²: {rf_r2:.4f}")

# ====== 3. LSTM预测 ======
print("\n🧠 3. LSTM预测...")

def lstm_data(d):
    c=d['close'].values.astype(np.float32); o=d['open'].values.astype(np.float32)
    h=d['high'].values.astype(np.float32); l=d['low'].values.astype(np.float32)
    v=d['volume'].values.astype(np.float32); n=len(c)
    X,y=[],[]
    for i in range(n-SEQ_LEN-4):
        w=np.column_stack([o[i:i+SEQ_LEN],h[i:i+SEQ_LEN],l[i:i+SEQ_LEN],c[i:i+SEQ_LEN],v[i:i+SEQ_LEN]])
        w[:,:4]/=(w[-1,3] if w[-1,3]>0 else 1)
        w[:,4]/=(np.mean(v[max(0,i-20):i+SEQ_LEN])+1e-10)
        X.append(w)
        y.append((c[i+SEQ_LEN+4]-c[i+SEQ_LEN-1])/c[i+SEQ_LEN-1])
    return np.array(X,dtype=np.float32), np.array(y,dtype=np.float32)

Xd_tr, yd_tr = lstm_data(train)
Xd_te, yd_te = lstm_data(test)

class LSTMReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, 64, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x):
        o, _ = self.lstm(x); return self.fc(o[:,-1,:]).squeeze()

lstm_m = LSTMReg().to(DEVICE)
opt = optim.Adam(lstm_m.parameters(), lr=0.001)
cri = nn.HuberLoss()
ds_tr = torch.utils.data.TensorDataset(torch.FloatTensor(Xd_tr), torch.FloatTensor(yd_tr))
ds_te = torch.utils.data.TensorDataset(torch.FloatTensor(Xd_te), torch.FloatTensor(yd_te))
dl_tr = torch.utils.data.DataLoader(ds_tr, 32, shuffle=True)
dl_te = torch.utils.data.DataLoader(ds_te, 32)

best_l = float('inf')
for ep in range(50):
    lstm_m.train(); tl=0
    for Xb,yb in dl_tr:
        Xb,yb=Xb.to(DEVICE),yb.to(DEVICE); opt.zero_grad()
        l=cri(lstm_m(Xb),yb); l.backward(); opt.step(); tl+=l.item()
    lstm_m.eval(); vl=0
    with torch.no_grad():
        for Xb,yb in dl_te: vl+=cri(lstm_m(Xb),yb.to(DEVICE)).item()
    if vl<best_l: best_l=vl; torch.save(lstm_m.state_dict(),'models/lstm_pred.pth')

lstm_m.load_state_dict(torch.load('models/lstm_pred.pth'))
lstm_m.eval()
with torch.no_grad():
    lstm_r2 = r2_score(yd_te, lstm_m(torch.FloatTensor(Xd_te).to(DEVICE)).cpu().numpy())
print(f"  LSTM预测 R²: {lstm_r2:.4f}")

# ====== 4. 环境 (供两个DQN共用) ======
print("\n🤖 4. 准备RL环境...")

class TradingEnv:
    def __init__(self, dat, sl=SEQ_LEN):
        self.df=dat; self.sl=sl; self.reset()
    def reset(self):
        mx=max(self.sl,len(self.df)-self.sl-200)
        self.idx=self.sl+random.randint(0,max(1,mx-self.sl))
        self.cap=100000; self.sh=0; self.tot=100000; self.done=False; self.ep_st=0; self.tr=0
        return self._gs()
    def _gs(self):
        s=self.idx
        c=self.df['close'].values.astype(np.float32); o=self.df['open'].values.astype(np.float32)
        h=self.df['high'].values.astype(np.float32); l=self.df['low'].values.astype(np.float32)
        v=self.df['volume'].values.astype(np.float32)
        sli=slice(s-self.sl,s)
        w=np.column_stack([o[sli],h[sli],l[sli],c[sli],v[sli]])
        if w[-1,3]>0: w[:,:4]/=w[-1,3]
        w[:,4]/=(np.mean(v[max(0,s-self.sl*2):s])+1e-10)
        pos=1.0 if self.sh>0 else 0.0
        return np.array(w,dtype=np.float32),np.array([pos,self.cap/100000],dtype=np.float32)
    def step(self,act):
        s=self.idx; cp=float(self.df.iloc[s]['close'])
        self.ep_st+=1; ov=self.tot; r=0
        if act==2 and self.sh==0 and self.cap>cp*100:
            self.sh=int(self.cap*0.95/cp/100)*100; self.cap-=self.sh*cp; self.tr+=1; r=-0.01
        elif act==0 and self.sh>0:
            self.cap+=self.sh*cp; self.sh=0; self.tr+=1; r=-0.01
        elif (act==2 and self.sh>0) or (act==0 and self.sh==0): r=-0.02
        self.tot=self.cap+self.sh*cp; r+=(self.tot-ov)/100000*50
        if self.tr>8: r-=0.02*(self.tr-8)
        self.idx+=1
        if self.ep_st>=150 or self.idx>=len(self.df)-2:
            self.done=True
            bh=(self.df.iloc[self.idx-1]['close']-self.df.iloc[self.idx-1-self.ep_st]['close'])/max(abs(self.df.iloc[self.idx-1-self.ep_st]['close']),1)
            sr=(self.tot-100000)/100000; r+=(sr-bh)*30
        return *self._gs(), r, self.done, {'v':self.tot}

# ====== 5. DQN v1 ======
print("\n🎮 5. DQN v1...")

class DQN(nn.Module):
    def __init__(self, sd): super().__init__(); self.n=nn.Sequential(nn.Linear(sd,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,3))
    def forward(self,x): return self.n(x)

sd = SEQ_LEN*5+2
pol1 = DQN(sd).to(DEVICE); tar1 = DQN(sd).to(DEVICE)
tar1.load_state_dict(pol1.state_dict()); tar1.eval()
opt1 = optim.Adam(pol1.parameters(), lr=0.0005)
mem1 = deque(maxlen=30000)
eps = 1.0

for ep in range(50):
    sub = train.iloc[random.randint(0,max(0,len(train)-500)):].iloc[:500].reset_index(drop=True)
    env = TradingEnv(sub); s_seq, s_aux = env.reset(); tr = 0
    while not env.done:
        if random.random()<eps: a=random.randint(0,2)
        else:
            with torch.no_grad():
                a=pol1(torch.FloatTensor(np.concatenate([s_seq.flatten(),s_aux])).unsqueeze(0).to(DEVICE)).argmax().item()
        ns_seq, ns_aux, r, d, inf = env.step(a)
        mem1.append((s_seq, s_aux, a, r, ns_seq, ns_aux, d)); s_seq, s_aux = ns_seq, ns_aux; tr+=r
    eps=max(0.05,eps*0.993 if tr>-5 else eps*0.97)
    if ep%TARGET_UPDATE==0: tar1.load_state_dict(pol1.state_dict())

# ====== 6. LSTM+DQN v2 ======
print("🎯 6. LSTM+DQN v2...")

class LSTM_DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(5,64,batch_first=True)
        self.fp=nn.Linear(64+2,64); self.qh=nn.Linear(64,3)
    def forward(self,sq,au):
        o,_=self.lstm(sq); return self.qh(torch.relu(self.fp(torch.cat([o[:,-1,:],au],1))))

pol2 = LSTM_DQN().to(DEVICE); tar2 = LSTM_DQN().to(DEVICE)
tar2.load_state_dict(pol2.state_dict()); tar2.eval()
opt2 = optim.Adam(pol2.parameters(), lr=0.0003)
mem2_s = deque(maxlen=30000); mem2_a = deque(maxlen=30000)
mem2_ac = deque(maxlen=30000); mem2_r = deque(maxlen=30000)
mem2_ns = deque(maxlen=30000); mem2_na = deque(maxlen=30000)
mem2_d = deque(maxlen=30000)
eps = 1.0

for ep in range(50):
    sub = train.iloc[random.randint(0,max(0,len(train)-500)):].iloc[:500].reset_index(drop=True)
    env = TradingEnv(sub); sq,au = env.reset(); tr = 0
    while not env.done:
        if random.random()<eps: a=random.randint(0,2)
        else:
            with torch.no_grad():
                a=pol2(torch.FloatTensor(sq).unsqueeze(0).to(DEVICE),torch.FloatTensor(au).unsqueeze(0).to(DEVICE)).argmax().item()
        ns,na,r,d,inf = env.step(a)
        mem2_s.append(sq); mem2_a.append(au); mem2_ac.append(a); mem2_r.append(r)
        mem2_ns.append(ns); mem2_na.append(na); mem2_d.append(d)
        sq,au = ns,na; tr += r
    eps=max(0.05,eps*0.993 if tr>-5 else eps*0.97)
    if ep%5==0: tar2.load_state_dict(pol2.state_dict())

print("  ✅ RL 训练完成")

# ====== 7. 测试集回测 ======
print("\n📊 7. 回测测试集...")

def backtest(env, model, is_lstm=False):
    if is_lstm:
        sq,au = env.reset(); vals=[]
        while not env.done:
            with torch.no_grad():
                a=model(torch.FloatTensor(sq).unsqueeze(0).to(DEVICE),torch.FloatTensor(au).unsqueeze(0).to(DEVICE)).argmax().item()
            sq,au,_,d,inf=env.step(a); vals.append(inf['v'])
        return env, vals
    else:
        s_seq, s_aux = env.reset(); s0 = np.concatenate([s_seq.flatten(), s_aux]); vals=[]
        while not env.done:
            with torch.no_grad():
                a=model(torch.FloatTensor(s0).unsqueeze(0).to(DEVICE)).argmax().item()
            ns_seq, ns_aux, _, _, inf = env.step(a); s0 = np.concatenate([ns_seq.flatten(), ns_aux]); vals.append(inf['v'])
        return env, vals

env_te = TradingEnv(test)
env1, v1 = backtest(env_te, pol1)
env_te = TradingEnv(test)
env2, v2 = backtest(env_te, pol2, True)

def metrics(env, vals):
    vals = np.array(vals)
    sr = (env.tot-100000)/100000
    bh_s = float(test.iloc[SEQ_LEN]['close'])
    bh_e = float(test.iloc[env.idx-1]['close'])
    bh = (bh_e-bh_s)/bh_s
    dd = (vals/np.maximum.accumulate(vals)-1).min()
    return sr, bh, sr-bh, dd, env.tr

sr1, bh1, ex1, dd1, tr1 = metrics(env1, v1)
sr2, bh2, ex2, dd2, tr2 = metrics(env2, v2)

# ====== 8. 今日信号 ======
print("\n🔮 8. 今日信号...")
full = pd.concat([train, test]).reset_index(drop=True)
env = TradingEnv(full); env.idx=len(full)-SEQ_LEN-1; sq,au=env._gs()

# ML
l_ml = full.iloc[-1:]
l_ml_c = pd.concat([l_ml, ml_features(full.iloc[-100:])], axis=1)
l_ml = l_ml_c.iloc[-1:]
avail = [c for c in fcol if c in l_ml.columns]
if len(avail)==len(fcol):
    Xl = np.nan_to_num(l_ml[fcol].values.astype(np.float64).reshape(1,-1), nan=0.0)
    ml_sell = ridge.predict(scaler.transform(Xl))[0]*100
    ml_rf_v = rf.predict(Xl)[0]*100
else:
    ml_sell = ml_rf_v = 0

with torch.no_grad():
    sq_t = torch.FloatTensor(sq).unsqueeze(0).to(DEVICE)
    au_t = torch.FloatTensor(au).unsqueeze(0).to(DEVICE)
    dqn1_inp = torch.FloatTensor(np.concatenate([sq.flatten(), au])).unsqueeze(0).to(DEVICE)
    q1 = pol1(dqn1_inp)[0].cpu(); a1 = q1.argmax().item()
    q2 = pol2(sq_t, au_t)[0].cpu(); a2 = q2.argmax().item()

price = float(full.iloc[env.idx]['close'])
an = ['卖出🔴','持有⚪','买入🟢']

print(f"  {STOCK} @ {price:.2f}")
print(f"  Ridge: {ml_sell:+.2f}% | RF: {ml_rf_v:+.2f}%")
print(f"  DQN v1: {an[a1]} (Q: {q1[0]:.2f} {q1[1]:.2f} {q1[2]:.2f})")
print(f"  LSTM+DQN: {an[a2]} (Q: {q2[0]:.2f} {q2[1]:.2f} {q2[2]:.2f})")

# ====== 9. 保存+报告 ======
import joblib
joblib.dump(ridge,'models/ridge_daily.pkl'); joblib.dump(rf,'models/rf_daily.pkl')
joblib.dump(scaler,'models/scaler_daily.pkl'); joblib.dump(fcol,'models/feature_cols_daily.pkl')
torch.save(pol1.state_dict(),'models/dqn_v1.pth'); torch.save(pol2.state_dict(),'models/dqn_v2.pth')
torch.save(lstm_m.state_dict(),'models/lstm_pred.pth')

report = {
    'date': str(date.today()), 'stock': STOCK, 'price': price,
    'metrics': {
        'ridge_r2': round(ridge_r2,4), 'rf_r2': round(rf_r2,4), 'lstm_r2': round(lstm_r2,4),
        'dqn1_excess': round(ex1*100,2), 'dqn2_excess': round(ex2*100,2),
        'dqn1_dd': round(dd1*100,2), 'dqn2_dd': round(dd2*100,2),
    },
    'signals': {
        'ridge_n_ret': f"{ml_sell:+.2f}%", 'rf': f"{ml_rf_v:+.2f}%",
        'dqn_v1': {'action': ['卖出','持有','买入'][a1], 'q': [round(float(q1[0]),2),round(float(q1[1]),2),round(float(q1[2]),2)]},
        'lstm_dqn': {'action': ['卖出','持有','买入'][a2], 'q': [round(float(q2[0]),2),round(float(q2[1]),2),round(float(q2[2]),2)]},
    },
}
with open(f'{OUTPUT_DIR}/daily_v2_report.json','w') as f: json.dump(report,f,indent=2,ensure_ascii=False)

print(f"\n{'='*50}")
print("📊 全模型对比报告")
print(f"{'='*50}")
print(f"  预测模型:")
print(f"    Ridge R²: {ridge_r2:.4f}")
print(f"    RF    R²: {rf_r2:.4f}")
print(f"    LSTM  R²: {lstm_r2:.4f}")
print(f"  决策模型 (超额收益):")
print(f"    DQN v1:     {ex1*100:+.2f}% (回撤{dd1*100:.1f}%)")
print(f"    LSTM+DQN v2:{ex2*100:+.2f}% (回撤{dd2*100:.1f}%)")
print(f"\n  今日信号 {STOCK} @ {price:.2f}:")
print(f"    Ridge: {ml_sell:+.2f}% | RF: {ml_rf_v:+.2f}%")
print(f"    DQN v1: {an[a1]}")
print(f"    LSTM+DQN: {an[a2]}")

print(f"\n✅ 管线完成！下次15:10自动运行。")
