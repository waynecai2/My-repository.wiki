import numpy as np

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

data = unpickle('/Users/caiweiyun/Downloads/cifar-10-batches-py/data_batch_1')


feature = data[b'data']
label = data[b'labels']



batch_size = 100

W = {}
W['W1'] = np.random.randn(10, 3072)*1e-3
W['W2'] = np.random.randn(10, 10)*1e-3

def forward_pass(W,x):
    A = {}
    A['A1'] = Sigmoid(W['W1'].dot(x.T))
    OP = W['W2'].dot(A['A1'])
    return A, OP

def Loss(OP,y):
    y_mat = np.zeros((10,batch_size))
    y_mat[y,np.arange(batch_size)] = 1
    loss = -np.sum((y_mat*np.log(OP)) + (1- y_mat)*np.log(1 - OP))/10000
    return loss

def Backword(OP, A, W, x, y):
    dw2 = np.zeros(W['W2'].shape)
    dw1 = np.zeros(W['W1'].shape)
    
    y_mat = np.zeros((10,batch_size))
    y_mat[y,np.arange(batch_size)] = 1
    da = (y_mat-OP)/OP*(1-OP)
    daw2 = A['A1']
    da1w1 = (A['A1']*(1 - A['A1']))
    daa1 = W['W2']

    for i in range(batch_size):
        dw2 += np.outer(da[:, i], daw2[:, i])
        dw1 += ((np.dot(da[:, i], daa1)).reshape(10,1))*np.outer(da1w1[:,i], x[i,:].T)
    dw2 = dw2/batch_size
    dw1 = dw1/batch_size
    return dw2, dw1



def Sigmoid(x):
    sm = 1/(1 + np.exp(-x))
    return sm

x = feature[:batch_size, :]
x.astype(np.float64)
x = np.subtract(x, np.mean(x), casting='unsafe')
y = label[0:batch_size]



lr = 0.0001
for i in range(10):
    A, OP = forward_pass(W, x[:batch_size, :])
    dw2, dw1 = Backword(OP, A, W, x, y)
    W['W1'] -= lr*dw1
    W['W2'] -= lr*dw2
    loss = Loss(OP, y[:batch_size])
    print('iter %d loss %f:' % (i, loss))
    
_, OP = forward_pass(W, x[:batch_size, :])



def Backword(OP, A, W, x, y):
    dw2 = np.zeros(W['W2'].shape)
    dw1 = np.zeros(W['W1'].shape)
    
    y_mat = np.zeros((10,batch_size))
    y_mat[y,np.arange(batch_size)] = 1
    da = (y_mat-OP)/OP*(1-OP)
    daw2 = A['A1']
    da1w1 = (A['A1']*(1 - A['A1'])).dot(x)
    daa1 = W['W2']

    for i in range(batch_size):
        dw2 += np.outer(da[:, i], daw2[:, i])
        dw1 += (da[:,0]*daa1).dot(da1w1)
    dw2 = dw2/batch_size
    dw1 = dw1/batch_size
    return dw2, dw1