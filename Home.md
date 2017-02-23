Welcome to the Nonlinear-Regression wiki!


import numpy as np
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline



# input x [1000 examples, 100 features], y[50 outputs]

x = np.random.uniform(10,100, size=(1000,15))
y = np.random.binomial(1, 0.1, size=(1000,5))

hidden_size1 = 25
hidden_size2 = 25

def preprocess(x):
    x = (x- np.mean(x, axis=0, keepdims = True))/(np.max(x, axis=0, keepdims = True)-np.min(x, axis=0, keepdims = True))
    return x

x = preprocess(x)


def Sigmoid(x, deriv=None):
    if deriv == None:
        return 1/(1+np.exp(-x))
    else:
        return (1-x)*x

def Tanh(x, deriv=None):
    if deriv == None:
        return 2*sigmoid(2*x) - 1
    else:
        return (1-x**2)

def Relu(x, deriv=None):
    if deriv == None:
        return(np.max(0,x))
    else:
        x[x<=0] = 0
        return x

def PRelu(x, deriv=None, alpha=0.01):
    if deriv == None:
        return(np.max(alpha*x, x))
    else:
        x[x<=0] = alpha
        return x

def softmax(x, deriv=None):
    if deriv == None:
        return(np.exp(x)/(np.sum(np.exp(x), axis = 1, keepdims=True)))
    else:
        x[np.argmax(x, axis=1)] -= 1
        return x


class FeedForward(object):
    def __init__(self, insize, outsize, activation):
        self.W = np.random.uniform(low=-(np.sqrt(6)/(np.sqrt(insize+outsize))), high = (np.sqrt(6)/(np.sqrt(insize+outsize))), size=(outsize, insize))
        self.b = np.zeros((1, outsize))
        self.activation = activation
        self.dW = np.zeros((outsize,insize))
        self.db = np.zeros((1, outsize))
        
    def forward(self, x):
        if self.activation == Sigmoid:
            return Sigmoid(np.dot(x,self.W.T)+self.b)
        elif self.activation == Tanh:
            return Tanh(np.dot(x, self.W.T)+self.b)
        elif self.activation == Relu:
            return(Relu(np.dot(x, self.W.T)+self.b))
        elif self.activation == PRelu:
            return PRelu(np.dot(x, self.W.T)+self.b)
        else:
            return self.activation(np.dot(self.W.T,x)+self.b)


onepass = [FeedForward(x.shape[1], hidden_size1, Sigmoid), FeedForward(hidden_size1, hidden_size2, Sigmoid), FeedForward(hidden_size2, y.shape[1], Sigmoid)]

batchsize = 20

learning_rate = 0.01

loss = []
for _ in range(10000):
    for j in range(int((x.shape[0]/batchsize))):
        input_x, input_y = x[j:j+batchsize], y[j:j+batchsize]
        saveh = []
        saveh = [input_x]
        params = []
        # forward pass
        for i in range(len(onepass)):  # pass from input to output for 4 layers (2 hidden + 1 ouput + 1 input)
            h = onepass[i].forward(input_x) # each layer output
            params += [onepass[i].W, onepass[i].b]  # saving parameters of each layer
            saveh += [h]  # saving hidden state value for backpropagation  it has [0,1,2,3 positions]
            input_x = h # giving each layer hidden state as input to next layer

        #for j in range(len(params)):
        #    print(params[j].shape)
        
        # loss for sigmoid
        ll = -np.mean(np.sum((input_y * np.log(h))+((1-input_y) * np.log(1-h)), axis=1))
        loss.append(ll)      
        # loss for softmax
        # loss = -np.mean(np.log(h[np.argmax(h, axis=1)]))
        
        #print(loss)
        
        # backward pass
        
        #softmax backward pass
        #dl = h[np.argmax(h, axis=1)] -1
        
        #sigmoid backward pas
        dl = h - input_y
        dparams = []
        for j in reversed(range(len(onepass))): #j=2,1,0
            onepass[j].dW = np.dot(saveh[j].T, dl).T
            onepass[j].db = np.sum(dl,axis=0, keepdims=True) 
            dparams += [onepass[j].db, onepass[j].dW]
            if j>0:
                dh = np.dot(dl, onepass[j].dW)
                dl = dh * Sigmoid(saveh[j])
        
        #for j in range(len(dparams)):
        #    print(dparams[j].shape)
        
        for par, dpar in zip(params, reversed(dparams)):
            par = par- (learning_rate*dpar)    
        #print(params)
    loss.append(ll)


plt.plot(range(len(loss)), loss)


