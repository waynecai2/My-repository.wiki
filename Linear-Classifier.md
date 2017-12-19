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
    loss = -np.log(np.exp(margin)/np.sum(np.exp(margin), axis = 0))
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
    
    
df = grad_loss(Wriper, W)