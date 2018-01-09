import numpy as np
import matplotlib.pyplot as plt
from itertools import chain

# hyperparameters
hidden_size = 100 # size of hidden layer of neurons
seq_length = 25 # number of steps to unroll the RNN for
learning_rate = 1e-1
step_size = 5

# model parameters
Wxh = np.random.randn(hidden_size, step_size)*0.01 # input to hidden
Whh = np.random.randn(hidden_size, hidden_size)*0.01 # hidden to hidden
Why = np.random.randn(step_size, hidden_size)*0.01 # hidden to output
bh = np.zeros((hidden_size, 1)) # hidden bias
by = np.zeros((step_size, 1)) # output bias


def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

data = unpickle('/Users/caiweiyun/Downloads/cifar-10-batches-py/data_batch_1')
x = data[b'data']
y = data[b'labels']

t = np.zeros([1, 3072])
t[:, :1024] = 0.299
t[:, 1024:2048] = 0.587
t[:, 2048:3072] = 0.114

grey = x*t
grey_im = grey[:, :1024] + grey[:, 1024:2048] + grey[:, 2048:3072]

Idx = []
for i in range(len(y)):
    if y[i] == 6:
        Idx.append(i)

dog = grey_im[Idx,:]
data = dog.reshape(1, -1)
data = (data - np.mean(data))/np.std(data)


#Show image
p = 2
plt.imshow(data[:, p*1024:(p+1)*1024].reshape(32,32))



def lossFun(inputs, targets, hprev):
  """
  inputs,targets are both list of integers.
  hprev is Hx1 array of initial hidden state
  returns the loss, gradients on model parameters, and last hidden state
  """
  #forward pass
  xs, y, hs, ys = {}, {}, {}, {}
  hs[-1] = np.copy(hprev)
  loss = 0
  for t in range(inputs.shape[1] - step_size + 1):
      xs[t] = inputs[:, t : (t + step_size)]
      y[t] = targets[:, t : (t + step_size)]
      hs[t] = np.tanh(np.dot(Wxh, xs[t].T) + np.dot(Whh, hs[t-1]) + bh)
      ys[t] = np.dot(Why, hs[t]) + by
      loss += np.sum((y[t].T - ys[t]) ** 2)
  
  #backword pass
  dWxh, dWhh, dWhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
  dbh, dby = np.zeros_like(bh), np.zeros_like(by)
  dhnext = np.zeros_like(hs[0])
  for t in reversed(range(inputs.shape[1] - step_size + 1)):
      dscore = - 2 * (y[t].T - ys[t])
      dWhy += np.dot(dscore, hs[t].T)
      dby += dscore
      dh = np.dot(Why.T, dscore) + dhnext
      dhraw = (1 - hs[t] * hs[t]) * dh
      dbh += dhraw
      dWxh += np.dot(dhraw, xs[t])
      dWhh += np.dot(dhraw, hs[t-1].T)
      dhnext = np.dot(Whh.T, dhraw)
  for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
      np.clip(dparam, -5, 5, out = dparam)
  return loss, dWxh, dWhh, dWhy, dbh, dby, hs[inputs.shape[1] - step_size]
    


def sample(h, seed_ix, data, n):
  """ 
  sample a sequence of integers from the model 
  h is memory state, seed_ix is seed letter for first time step
  """
  x = data[:, seed_ix * step_size : (seed_ix + 1) * step_size].T
  ixes = []
  for t in range(n):
    h = np.tanh(np.dot(Wxh, x) + np.dot(Whh, h) + bh)
    y = np.dot(Why, h) + by
    x = y
    ixes.append(y)
  return ixes


n, p = 0, 0
mWxh, mWhh, mWhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
mbh, mby = np.zeros_like(bh), np.zeros_like(by) # memory variables for Adagrad
smooth_loss = -np.log(1.0/255)*seq_length # loss at iteration 0
while True:
  # prepare inputs (we're sweeping from left to right in steps seq_length long)
  if p+seq_length+1 >= len(data) or n == 0: 
    hprev = np.zeros((hidden_size,1)) # reset RNN memory
    p = 0 # go from start of data
  inputs = data[:, p:p+seq_length]
  targets = data[:, p+1:p+seq_length+1]

  # sample from the model now and then
  if n % 100 == 0:
    sample_ix = sample(hprev, 9, data, 205)
    sample_ix = np.array(list(chain(*sample_ix)))
    plt.imshow(sample_ix[0:1024,:].reshape(32, 32))

  # forward seq_length characters through the net and fetch gradient
  loss, dWxh, dWhh, dWhy, dbh, dby, hprev = lossFun(inputs, targets, hprev)
  smooth_loss = smooth_loss * 0.999 + loss * 0.001
  if n % 100 == 0: print( 'iter %d, loss: %f' % (n, smooth_loss)) # print progress
  
  # perform parameter update with Adagrad
  for param, dparam, mem in zip([Wxh, Whh, Why, bh, by], 
                                [dWxh, dWhh, dWhy, dbh, dby], 
                                [mWxh, mWhh, mWhy, mbh, mby]):
    mem += dparam * dparam
    param += -learning_rate * dparam / np.sqrt(mem + 1e-8) # adagrad update

  p += seq_length # move data pointer
  n += 1 # iteration counter 