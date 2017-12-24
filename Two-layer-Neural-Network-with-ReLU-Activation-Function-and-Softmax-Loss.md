import numpy as np

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

data = unpickle('/Users/caiweiyun/Downloads/cifar-10-batches-py/data_batch_1')


feature = data[b'data'] ##data is cifar-10 data from http://www.cs.toronto.edu/~kriz/cifar.html
label = data[b'labels']

batch_size = 100

W = {}
W['W1'] = np.random.randn(1000, 3072)/np.square(3072)
W['W2'] = np.random.randn(10, 1000)/np.square(3072)

def forward_pass(W,x):
    A = {}
    A['A1'] = np.maximum(0, W['W1'].dot(x.T))
    A['A2'] = W['W2'].dot(A['A1'])
    OP = softmax(A['A2'])
    return A, OP

def Loss(OP,y):
    y_mat = np.zeros((10,))
    y_mat[y] = 1
    loss = -np.sum((y_mat*np.log(OP)) + (1- y_mat)*np.log(1 - OP))/100
    return loss

def Backword(OP, A, W, x, y):
    """
    -OP one Output of the network
    -A  Activitions of the network
    -W  W matrix
    -x  one input
    -y  one output
    """
    dw2 = np.zeros(W['W2'].shape)
    dw1 = np.zeros(W['W1'].shape)
    
    y_mat = np.zeros((10,))
    y_mat[y] = 1
    dyhat = (y_mat-OP)/OP*(1-OP)
    dyhatda1 = ((np.sum(np.exp(A['A2'])) - np.exp(A['A2']))*np.exp(A['A2'])/(np.sum(np.exp(A['A2'])))**2)
    da1w2 = A['A1']
    da1da2 = W['W2']
    da2dw2 = np.maximum(0, A['A1'])
    dw2 = np.outer(dyhat * dyhatda1, da1w2)
#    dw1 = np.outer(((np.dot(da1da2.T, dyhat * dyhatda1)) * da2dw2).reshape(W['W2'].shape[1],1), x)
    dw1 = np.outer(x.reshape(3072, 1), ((np.dot(da1da2.T, dyhat * dyhatda1)) * da2dw2))
    return dw2, dw1.T

def update_mini_batch(lr, W):
    dw2 = np.zeros(W['W2'].shape)
    dw1 = np.zeros(W['W1'].shape)
    los = 0.
    for i in range(batch_size):
        A, OP = forward_pass(W,x[i, :])
        deltaw2, deltaw1 = Backword(OP, A, W, x[i, :], y[i])
        dw2 += deltaw2
        dw1 += deltaw1
        los += Loss(OP,y[i])
    
    W['W2'] += lr*(dw2/batch_size)
    W['W1'] += lr*(dw1/batch_size)
    loss = los/batch_size
    return loss
    

def Sigmoid(x):
    sm = 1/(1 + np.exp(-x + 1e-9))
    return sm

def softmax(m):
    out = np.exp(m + 1e-9)/np.sum(np.exp(m + 1e-9), axis = 0)
    return out


x = feature[:batch_size, :]
x.astype(np.float64)
x = np.subtract(x, np.mean(x), casting='unsafe') ##Normlize data
y = label[0:batch_size]
lr = 0.0008

for j in range(100):
    loss = update_mini_batch(lr, W)
    print('iter %d, loss = %f' %(j, loss))
    print(loss)




x1 = x
y1 = y
i = 3
x = x[i, :]
y = y[i]





OP[:, 3]
y[3]




_, OP = forward_pass(W,x)
Yte_predict = np.argmax(OP, axis = 0)
np.mean(Yte_predict == y)