# 2026_computer_vision/gunsurgalt/conv.ipynb

Source notebook: [`2026_computer_vision/gunsurgalt/conv.ipynb`](../2026_computer_vision/gunsurgalt/conv.ipynb)

## Cell 1

```python
import numpy as np

def conv_forward_naive(x, w, b, conv_param):
    """
    x: (N, C, H, W)
    w: (F, C, HH, WW)
    b: (F,)
    conv_param: {'stride': s, 'pad': p}

    returns:
    out: (N, F, H_out, W_out)
    cache
    """
    stride = conv_param['stride']
    pad = conv_param['pad']

    N, C, H, W = x.shape
    F, _, HH, WW = w.shape

    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    out = np.zeros((N, F, H_out, W_out))

    x_padded = np.pad(
        x,
        ((0, 0), (0, 0), (pad, pad), (pad, pad)),
        mode='constant'
    )

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW

                    x_slice = x_padded[n, :, h_start:h_end, w_start:w_end]
                    out[n, f, i, j] = np.sum(x_slice * w[f]) + b[f]

    cache = (x, w, b, conv_param, x_padded)
    return out, cache
```

## Cell 2

```python
def conv_backward_naive(dout, cache):
    """
    dout: upstream gradient, shape (N, F, H_out, W_out)

    returns:
    dx: gradient w.r.t x, shape (N, C, H, W)
    dw: gradient w.r.t w, shape (F, C, HH, WW)
    db: gradient w.r.t b, shape (F,)
    """
    x, w, b, conv_param, x_padded = cache
    stride = conv_param['stride']
    pad = conv_param['pad']

    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    _, _, H_out, W_out = dout.shape

    dx_padded = np.zeros_like(x_padded)
    dw = np.zeros_like(w)
    db = np.zeros_like(b)

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    h_end = h_start + HH
                    w_start = j * stride
                    w_end = w_start + WW

                    x_slice = x_padded[n, :, h_start:h_end, w_start:w_end]
                    db[f] += dout[n, f, i, j]
                    dw[f] += x_slice * dout[n, f, i, j]
                    dx_padded[n, :, h_start:h_end, w_start:w_end] += w[f] * dout[n, f, i, j]

    dx = dx_padded[:, :, pad:pad+H, pad:pad+W]
    return dx, dw, db
```

## Cell 3

```python
x = np.random.randn(2, 3, 5, 5)
w = np.random.randn(4, 3, 3, 3)  
b = np.random.randn(4)
conv_param = {'stride': 1, 'pad': 1}
sig = 0.1
u = 0.5
m = 1/np.sqrt(2*np.pi*sig**2) * np.exp(-((u**2)+w**2)/(2*sig**2))  

out, cache = conv_forward_naive(x, w, b, conv_param)
print("out shape:", out.shape)


dout = np.random.randn(*out.shape)
dx, dw, db = conv_backward_naive(dout, cache)

print("dx shape:", dx.shape)
print("dw shape:", dw.shape)
print("db shape:", db.shape)
```

## Cell 4

```python
class ConvLayer:
    def __init__(self, filter_dim = 3, num_kern=8, stride = 1, pad = 0, alpha=0.01):
        self.filter_dim = filter_dim
        self.stride = stride
        self.pad = pad
        self.alpha = alpha
        self.num_kernels = num_kern
        self.W = None
        self.b = None

    def _init_params(self, in_channels):
        scale = np.sqrt(1.0 / (in_channels * self.filter_dim * self.filter_dim))
        self.W = np.random.randn(self.num_kernels, in_channels, self.filter_dim, self.filter_dim) * scale
        self.b = np.zeros(self.num_kernels)

    def convolving(self, X, fil, dimen_x, dimen_y):
        z = np.zeros((dimen_x, dimen_y))
        F = fil.shape[0]
        for i in range(dimen_x):
            for ii in range(dimen_y):
                temp = X[i*self.stride:i*self.stride+self.filter_dim,
         ii*self.stride:ii*self.stride+self.filter_dim] * fil
                z[i,ii] = temp.sum()
        return z

    def forward_pass(self, X):
        self.X = X
        N, C, H, W = X.shape
        if self.W is None:
            self._init_params(C)
        if self.pad > 0:
            Xp = np.pad(X, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)), mode='constant')
        else:
            Xp = X
        self.Xp = Xp
        H_out = (Xp.shape[2] - self.filter_dim) // self.stride + 1
        W_out = (Xp.shape[3] - self.filter_dim) // self.stride + 1
        out = np.zeros((N, self.num_kernels, H_out, W_out))

        for n in range(N):
            for k in range(self.num_kernels):
                for i in range(H_out):
                    hs = i * self.stride
                    for j in range(W_out):
                        ws = j * self.stride
                        region = Xp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim]
                        out[n, k, i, j] = np.sum(region * self.W[k]) + self.b[k]

        self.z = out
        return out

    def backprop(self, grad_z):
        N, K, H_out, W_out = grad_z.shape
        _, C, H_pad, W_pad = self.Xp.shape

        dXp = np.zeros_like(self.Xp)
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        for n in range(N):
            for k in range(K):
                for i in range(H_out):
                    hs = i * self.stride
                    for j in range(W_out):
                        ws = j * self.stride
                        g = grad_z[n, k, i, j]
                        region = self.Xp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim]

                        dXp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim] += self.W[k] * g
                        dW[k] += region * g
                        db[k] += g

        if self.pad > 0:
            dX = dXp[:, :, self.pad:H_pad - self.pad, self.pad:W_pad - self.pad]
        else:
            dX = dXp

        self.grad_filter = dW / N
        self.grad_bias = db / N
        return dX

    def applying_sgd(self):
        self.W -= self.alpha * self.grad_filter
        self.b -= self.alpha * self.grad_bias

    def change_alpha(self):
        self.alpha = self.alpha / 10

```

