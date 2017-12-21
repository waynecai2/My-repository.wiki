batch_size = 10000


W = {}
W['W1'] = np.random.randn(10, 3072)*1e-2
W['W2'] = np.random.randn(10, 10)*1e-2

def forward_pass(W,x):
    A = {}
    A['A1'] = Sigmoid(W['W1'].dot(x.T))
    OP = Sigmoid(W['W2'].dot(A['A1']))
    return A, OP

def Loss(OP,y):
    y_mat = np.zeros((10,batch_size))
    y_mat[y,np.arange(batch_size)] = 1
    loss = np.sum((y_mat*np.log(OP)) + (1- y_mat)*np.log(1 - OP))/10000
    return loss

def Sigmoid(x):
    sm = 1/(1 + np.exp(-x))
    return sm