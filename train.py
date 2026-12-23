import numpy as np, pandas as pd, json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score
np.random.seed(42)
os.makedirs("hasil", exist_ok=True)
df = pd.read_csv("transaksi_fraud.csv")
df = df.drop(columns=["transaction_id"])
df["amount_idr"] = np.log1p(df["amount_idr"])
df = pd.get_dummies(df, columns=["merchant_category", "channel"])
X = df.drop(columns=["is_fraud"]).values.astype(float)
y = df["is_fraud"].values.astype(float).reshape(-1,1)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train); X_val = scaler.transform(X_val); X_test = scaler.transform(X_test)
w_pos = (y_train==0).sum() / (y_train==1).sum()
def tanh(x): return np.tanh(x)
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
class MLP:
    def __init__(self, n_in, h1=16, h2=16):
        def xav(f_in, f_out): return np.random.randn(f_in, f_out)*np.sqrt(1.0/f_in)
        self.W1=xav(n_in,h1); self.b1=np.zeros((1,h1)); self.W2=xav(h1,h2); self.b2=np.zeros((1,h2)); self.W3=xav(h2,1); self.b3=np.zeros((1,1))
        self.vW1=np.zeros_like(self.W1); self.vb1=np.zeros_like(self.b1); self.vW2=np.zeros_like(self.W2); self.vb2=np.zeros_like(self.b2); self.vW3=np.zeros_like(self.W3); self.vb3=np.zeros_like(self.b3)
    def forward(self, X):
        self.A1=tanh(X@self.W1+self.b1); self.A2=tanh(self.A1@self.W2+self.b2); self.A3=sigmoid(self.A2@self.W3+self.b3); return self.A3
    def backward(self, X, y, y_hat):
        m=X.shape[0]; w=np.where(y==1, w_pos, 1.0); dZ3=(y_hat-y)*w/m; dW3=self.A2.T@dZ3; db3=np.sum(dZ3,axis=0,keepdims=True)
        dZ2=(dZ3@self.W3.T)*(1-self.A2**2); dW2=self.A1.T@dZ2; db2=np.sum(dZ2,axis=0,keepdims=True)
        dZ1=(dZ2@self.W2.T)*(1-self.A1**2); dW1=X.T@dZ1; db1=np.sum(dZ1,axis=0,keepdims=True); return dW1,db1,dW2,db2,dW3,db3
    def update(self, grads, eta, beta):
        dW1,db1,dW2,db2,dW3,db3=grads
        for v,g,attr in [(self.vW1,dW1,"W1"),(self.vb1,db1,"b1"),(self.vW2,dW2,"W2"),(self.vb2,db2,"b2"),(self.vW3,dW3,"W3"),(self.vb3,db3,"b3")]:
            v[:]=beta*v+g; setattr(self, attr, getattr(self, attr)-eta*v)
def bce(y, y_hat):
    eps=1e-12; y_hat=np.clip(y_hat,eps,1-eps); w=np.where(y==1,w_pos,1.0); return -np.mean(w*(y*np.log(y_hat)+(1-y)*np.log(1-y_hat)))
def train_model(beta):
    model=MLP(X_train.shape[1],16,16); best=float("inf"); best_w=None; wait=0; tr=[]; va=[]
    for epoch in range(100):
        idx=np.random.permutation(len(X_train)); Xs,ys=X_train[idx],y_train[idx]
        for i in range(0,len(Xs),64):
            xb,yb=Xs[i:i+64],ys[i:i+64]; yh=model.forward(xb); model.update(model.backward(xb,yb,yh),0.02,beta)
        tl=bce(y_train,model.forward(X_train)); vl=bce(y_val,model.forward(X_val)); tr.append(tl); va.append(vl)
        if vl<best-1e-4: best=vl; wait=0; best_w=(model.W1.copy(),model.b1.copy(),model.W2.copy(),model.b2.copy(),model.W3.copy(),model.b3.copy())
        else: wait+=1
        if wait>=10: break
    model.W1,model.b1,model.W2,model.b2,model.W3,model.b3=best_w; return model,tr,va
def find_thr(model):
   
