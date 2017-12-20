import numpy as np

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

data = unpickle('C:\\NotBackedUp\\cifar-10-python.tar\\cifar-10-batches-py\\data_batch_1')

x = data[b'data']
y = data[b'labels']

W = np.random.randn(10, 3072) * 1e-5

def loss(x, y, W):
    margin = W.dot(x.T)
    margin -= np.max(margin)
    loss = -np.log(np.exp(margin[y, np.arange(10000)])/np.sum(np.exp(margin), axis = 0))
    total_loss = np.sum(loss)/10000
    return total_loss

def Wriper(W):
    return loss(x, y, W)

def grad_loss(f, W):
#
#    -f is a function 
#    -w is the weight of input

    h = 1e-5
    temp_loss = f(W)
    derive = np.zeros(W.shape)
    
    it = np.nditer(W, flags = ['multi_index'], op_flags = ['readwrite'])
    while not it.finished:
        ix = it.multi_index
        old_value = W[ix]
        W[ix] += h
        derive[ix] = (f(W) - temp_loss)/h
        W[ix] = old_value
        it.iternext()
#    W_new = W - derive
    return derive

def calculus_loss(x, y, W):
#Only for cross-entropy loss
    margin = W.dot(x.T)
    margin -= np.max(margin)
    y_hat = np.exp(margin)/np.sum(np.exp(margin), axis = 0)
    y_mat = np.zeros(y_hat.shape)
    y_mat[y,np.arange(10000)] = 1
    dwy = np.zeros(W.shape)
    for i in range(10000):
        dwy += np.outer((y_mat[:,i] - y_hat[:,i]), x[i,:])
    dwy = dwy/10000
    return dwy





#df = grad_loss(Wriper, W)
W = np.random.randn(10, 3072) * 1e-5
lamda = 0.0000003

for i in range(100):
    df = calculus_loss(x, y, W)
    W -= lamda*df
    l = Wriper(W)
    print('loss = %f' %(l))



"""
def calculus_loss(x, y, W):
#Only for cross-entropy loss
    margin = W.dot(x.T)
    margin -= np.max(margin)
    y_hat = np.exp(margin)/np.sum(np.exp(margin), axis = 0)
    y_mat = np.zeros(y_hat.shape)
    y_mat[y,np.arange(10000)] = 1
    dwy = np.zeros(W.shape)
    dwj = []
    dwjx = np.zeros(W.shape)
    dw = np.zeros(W.shape)
    for i in range(10000):
        dwy += np.outer((y_hat[:,i] -y_mat[:,i]), x[i,:])
        nom = (y_mat[:,i] - y_hat[:,i]) * np.exp(W.dot(x[i,:]))
        dnom = np.sum(np.exp(W.dot(x[i,:]))) - np.exp(W.dot(x[i,:]))
        dwj = nom/dnom
        dwj[y[i]] = 0
        dwjx += np.outer(dwj, x[i,:])
    dw = (dwy + dwjx)/10000
    return dw
"""

score = W.dot(x.T)
Yte_predict = np.argmax(score, axis = 0)
np.mean(Yte_predict == y)






def calculus_loss(x, y, W):
#Only for cross-entropy loss
    margin = W.dot(x.T)
    margin -= np.max(margin)
    y_hat = np.exp(margin)/np.sum(np.exp(margin), axis = 0)
    y_mat = np.zeros(y_hat.shape)
    y_mat[y,np.arange(10000)] = 1
    dwy = np.zeros(W.shape)
    dw = np.zeros(W.shape)
    dwnn = np.zeros(W.shape)
    for i in range(10000):
        dwy += np.outer((y_hat[:,i] -y_mat[:,i]), x[i,:])
        nom = np.outer((y_mat[:,i] - y_hat[:,i]), np.exp(W.dot(x[i,:])))
        np.fill_diagonal(nom, 0)
        dnom = np.sum(np.exp(W.dot(x[i,:]))) - np.exp(W.dot(x[i,:]))
        dwn = nom/dnom
        for j in range(10):
            dwnn += np.outer(dwn[j,:], x[i,:])
    dw = (dwy + dwnn)/10000
    return dw
